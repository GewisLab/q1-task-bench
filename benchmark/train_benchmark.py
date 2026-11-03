#!/usr/bin/env python3
"""官方 mjlab 栈的**训练吞吐基准**（GPU/NPU 通用，可复现）。

与 `benchmark/run_benchmark.py` 的分工：那个评的是**训练出来的策略有多准**
（指标对齐 mjlab 官方 generate_report.py）；本脚本测的是**训练链路有多快**
（稳态 env-steps/s、启动开销、显存峰值），是后续一切速度优化的对照基准。

测量方法（不改动官方任何代码）：

  1. 直接导入官方的 `scripts/train.py:run_train()` 驱动训练，保证测的就是
     官方链路的真实行为，而不是我们的复现；
  2. **差分计时**：分别跑 N1、N2 两次不同迭代数，稳态每次迭代成本取边际值
     ``(T2 - T1) / (N2 - N1)``。官方启动（建环境 + MuJoCo Warp 编译）要几十秒，
     在小迭代数下会淹没学习循环本身，单次计时会把启动开销算进吞吐；
  3. 显存同时记两个口径：torch allocator 峰值（`max_memory_allocated`）与
     进程真实占用（轮询 `nvidia-smi --query-compute-apps`，含 Warp 在 torch
     分配器之外的开辟）。

报告里带 stack 的 git HEAD 与 motion 文件的 SHA256——"与官方一致"必须可对账，
否则数字没有意义。

用法：
    python benchmark/train_benchmark.py --task Q1-Tracking-No-State-Estimation \
        --motion-file /path/to/q1_getUp.npz --num-envs 512 --iters 20 60 \
        [--repo /root/autodl-tmp/repos/primebot_rl_mjlab] \
        [--output reports/train_bench_<ts>.json]

子进程模式（`--child`）由父进程自动调用，不建议手工使用。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from protocol import collect_env_info, setup_training_device  # noqa: E402

#: 默认差分计时的两个迭代数（小规模，能和正在跑的基线训练共存）
DEFAULT_ITERS = (20, 60)


# ---------------------------------------------------------------- 子进程：跑官方训练

def run_child(args: argparse.Namespace) -> int:
    """在子进程里驱动官方训练，计量后把结果以一行的 JSON 打到 stdout。"""
    import hashlib
    import torch

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    os.chdir(repo)

    # 官方入口（与 scripts/train.py 相同的行为，只是我们为了计量而内联调用）
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from scripts.train import TrainConfig, run_train

    cfg = TrainConfig.from_task(args.task)
    # TrainConfig 是 frozen dataclass，顶层字段只能用 replace 改（motion_file/video/
    # gpu_ids 都在这一层）；agent/env 子配置官方自己也在改（run_train 里就改了 seed），
    # 可直接赋值。
    cfg = replace(
        cfg,
        motion_file=str(Path(args.motion_file).resolve()),
        video=False,                # 基准不录视频，避免渲染开销混入
        gpu_ids=[args.gpu],
    )
    cfg.agent.max_iterations = args.max_iterations
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = args.seed
    cfg.agent.seed = args.seed
    # mjlab 的 RslRlBaseRunnerCfg.logger 默认是 "wandb"，Q1 tracking 配置没有覆盖它，
    # 官方基线是靠在 CLI 上传 --agent.logger tensorboard 才跑起来的。基准必须显式
    # 设定，否则会掉进 wandb 要 api_key 的坑（无头环境直接崩）。
    cfg.agent.logger = args.logger
    if args.experiment_name:
        cfg.agent.experiment_name = args.experiment_name
    # 基准要可复现：不要续跑
    cfg.agent.resume = False

    motion_bytes = Path(cfg.motion_file).read_bytes()
    stack_head = _git_head(repo)

    log_dir = repo / "logs" / "rsl_rl" / args.experiment_name / (
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_bench{args.max_iterations}")
    log_dir.mkdir(parents=True, exist_ok=True)

    # 官方在 launch_training 里设的环境变量，这里保持一致
    # 设备环境变量必须由我们设：run_train 自己只读 CUDA_VISIBLE_DEVICES，
    # 不设就会静默退化到 cpu（见 protocol.setup_training_device 的说明）。
    device = setup_training_device([args.gpu])
    if not device.startswith("cuda") and not args.allow_cpu:
        raise SystemExit(
            f"训练设备解析为 {device!r}，不是 cuda。基准测 CPU 速度没有意义，"
            f"确认要测 CPU 请加 --allow-cpu")

    t0 = time.perf_counter()
    run_train(args.task, cfg, log_dir)
    wall = time.perf_counter() - t0

    cuda_peak_alloc = cuda_peak_reserved = None
    if torch.cuda.is_available():
        cuda_peak_alloc = int(torch.cuda.max_memory_allocated())
        cuda_peak_reserved = int(torch.cuda.max_memory_reserved())

    result = {
        "max_iterations": args.max_iterations,
        "wall_time_s": round(wall, 3),
        "torch_cuda_peak_allocated_bytes": cuda_peak_alloc,
        "torch_cuda_peak_reserved_bytes": cuda_peak_reserved,
        "motion_file": cfg.motion_file,
        "motion_file_sha256": hashlib.sha256(motion_bytes).hexdigest(),
        "stack_git_head": stack_head,
        "num_envs": args.num_envs,
        "steps_per_env": int(cfg.agent.num_steps_per_env),
        "seed": args.seed,
        "logger": args.logger,
        "device": device,
    }
    print("BENCH_JSON " + json.dumps(result), flush=True)
    return 0


def _git_head(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- 父进程：差分计时

def _poll_process_memory(pid: int, stop: threading.Event, out: dict) -> None:
    """轮询 nvidia-smi，记录子进程的真实显存占用峰值（含 torch 分配器之外的开辟）。"""
    peak = 0
    while not stop.is_set():
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            for line in res.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0] == str(pid):
                    peak = max(peak, int(parts[1]) * 1024 * 1024)
        except Exception:  # noqa: BLE001
            pass
        stop.wait(0.5)
    out["nvidia_smi_peak_bytes"] = peak


def run_one(parent_args: argparse.Namespace, iters: int, tag: str) -> dict:
    """跑一次训练并收集计量结果（含轮询子进程的真实显存占用）。"""
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--child",
        "--task", parent_args.task,
        "--motion-file", parent_args.motion_file,
        "--repo", parent_args.repo,
        "--num-envs", str(parent_args.num_envs),
        "--max-iterations", str(iters),
        "--seed", str(parent_args.seed),
        "--gpu", str(parent_args.gpu),
        "--logger", parent_args.logger,
        "--experiment-name", parent_args.experiment_name,
        *(["--allow-cpu"] if parent_args.allow_cpu else []),
    ]
    print(f"── [{tag}] {parent_args.num_envs} envs × {iters} iterations …", flush=True)

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    mem: dict = {"nvidia_smi_peak_bytes": 0}
    stop = threading.Event()
    poller = threading.Thread(target=_poll_process_memory, args=(proc.pid, stop, mem), daemon=True)
    poller.start()

    stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - t0
    stop.set()
    poller.join(timeout=2)

    if proc.returncode != 0:
        sys.stderr.write(stdout[-4000:] + "\n" + stderr[-4000:] + "\n")
        raise RuntimeError(f"[{tag}] 训练子进程失败（退出码 {proc.returncode}）")

    payload = None
    for line in stdout.splitlines():
        if line.startswith("BENCH_JSON "):
            payload = json.loads(line[len("BENCH_JSON "):])
    if payload is None:
        sys.stderr.write(stdout[-4000:] + "\n")
        raise RuntimeError(f"[{tag}] 子进程没有输出计量结果")

    payload["wall_time_s"] = round(elapsed, 3)  # 含 Python 启动与 import 的总耗时
    payload["nvidia_smi_peak_bytes"] = mem["nvidia_smi_peak_bytes"]
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="官方 mjlab 栈训练吞吐基准")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True,
                        help="tracking 任务的参考动作 npz（基准请用官方 q1_getUp.npz）")
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab",
                        help="官方栈仓库路径")
    parser.add_argument("--num-envs", type=int, default=512,
                        help="并行环境数。默认 512 是为了能和正在跑的基线训练共存；"
                             "生产配置是 4096，绝对值会不同，对比时用同一档")
    parser.add_argument("--iters", type=int, nargs="+", default=list(DEFAULT_ITERS),
                        help="差分计时用的迭代数列表（至少两个）")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子；默认取任务配置里的值（保证与官方一致）")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--logger", default="tensorboard", choices=("tensorboard", "wandb"),
                        help="与官方基线一致用 tensorboard；mjlab 默认是 wandb（无头环境会崩）")
    parser.add_argument("--experiment-name", default="q1_tracking_bench",
                        help="写官方 logs/ 下的实验名，避免污染基线训练的日志目录")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-iterations", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--allow-cpu", action="store_true",
                        help="允许测 CPU 速度（默认拒绝，防止把 CPU 跑当成 GPU 基准）")
    args = parser.parse_args()

    if args.child:
        return run_child(args)

    if args.seed is None:
        # 取任务配置的默认种子，保证基准与官方默认行为一致
        repo = Path(args.repo).resolve()
        sys.path.insert(0, str(repo))
        sys.path.insert(0, str(repo / "src"))
        os.chdir(repo)
        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from scripts.train import TrainConfig
        args.seed = int(TrainConfig.from_task(args.task).agent.seed)
        print(f"[INFO] 使用任务默认种子 seed={args.seed}")

    iters = sorted(args.iters)
    if len(iters) < 2:
        parser.error("--iters 至少给两个值才能做差分计时")

    runs = [run_one(args, n, f"run{i}") for i, n in enumerate(iters)]

    # ---- 差分计时：用最小两次的边际成本算稳态吞吐 ----
    (n1, t1), (n2, t2) = (runs[0]["max_iterations"], runs[0]["wall_time_s"]), \
                         (runs[-1]["max_iterations"], runs[-1]["wall_time_s"])
    per_iter_s = (t2 - t1) / (n2 - n1)
    steps_per_iter = runs[0]["num_envs"] * runs[0]["steps_per_env"]
    steady_steps_per_s = steps_per_iter / per_iter_s
    startup_s = t1 - n1 * per_iter_s

    report = {
        "benchmark": "official_train_throughput",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "task": args.task,
        "config": {
            "num_envs": runs[0]["num_envs"],
            "steps_per_env": runs[0]["steps_per_env"],
            "seed": runs[0]["seed"],
            "motion_file": runs[0]["motion_file"],
            "motion_file_sha256": runs[0]["motion_file_sha256"],
            "stack_git_head": runs[0]["stack_git_head"],
            "gpu": args.gpu,
            "logger": runs[0].get("logger"),
            "device": runs[0].get("device"),
        },
        "runs": runs,
        "steady_state": {
            "per_iteration_s": round(per_iter_s, 4),
            "env_steps_per_sec": round(steady_steps_per_s, 1),
            "startup_overhead_s": round(startup_s, 2),
        },
        "environment": collect_env_info(),
    }
    _print_summary(report)

    out = args.output or (BENCH_DIR.parent / "reports" /
                          f"train_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n报告已写入 {out}")
    return 0


def _print_summary(r: dict) -> None:
    ss = r["steady_state"]
    cfg = r["config"]
    print()
    print("=" * 64)
    print(f" 官方栈训练吞吐基准 — {r['task']}")
    print("=" * 64)
    print(f"  配置        : {cfg['num_envs']} envs × {cfg['steps_per_env']} steps/env, "
          f"seed={cfg['seed']}")
    print(f"  stack HEAD  : {cfg['stack_git_head']}")
    print(f"  设备        : {cfg.get('device')}")
    print(f"  logger      : {cfg.get('logger')}")
    print(f"  motion SHA  : {cfg['motion_file_sha256'][:16]}… "
          f"({Path(cfg['motion_file']).name})")
    for run in r["runs"]:
        print(f"  run {run['max_iterations']:>4} iters : {run['wall_time_s']:>8.2f} s")
    print(f"  稳态每次迭代 : {ss['per_iteration_s']:.4f} s")
    print(f"  稳态吞吐     : {ss['env_steps_per_sec']:,.0f} env-steps/s")
    print(f"  启动开销     : {ss['startup_overhead_s']:.1f} s")
    for run in r["runs"]:
        alloc = run.get("torch_cuda_peak_allocated_bytes")
        smi = run.get("nvidia_smi_peak_bytes")
        parts = []
        if alloc:
            parts.append(f"{alloc / 1024**3:.2f} GiB allocated / "
                         f"{run['torch_cuda_peak_reserved_bytes'] / 1024**3:.2f} GiB reserved")
        if smi:
            parts.append(f"{smi / 1024**3:.2f} GiB 进程实际占用")
        if parts:
            print(f"  显存峰值 ({run['max_iterations']:>3} iters): {'，'.join(parts)}")
    print("=" * 64)


if __name__ == "__main__":
    raise SystemExit(main())
