#!/usr/bin/env python3
"""对比官方栈与打了优化补丁的 fork：数值等价性 + 实测提速。

做法：用**官方 CLI 同一条路径**各跑一次同样规模、同样 seed 的短训练，
抓取每次迭代的 Mean reward 序列逐位对比。走 CLI 而不是 import，是为了和
生产运行的代码路径完全一致（少一层自己的包装）。

补丁内容见 q1-task-bench/patches/mjlab-circular-buffer-no-sync.patch
（去掉 CircularBuffer 的两次强制同步）。fork 用 PYTHONPATH 遮蔽 editable
安装，不改动安装本身。

用法：
    python benchmark/compare_fork_vs_official.py --num-envs 2048 --iters 20 \
        --motion-file <q1_getUp.npz> [--fork /root/autodl-tmp/repos/forks/mjlab-opt]

判定：
  - reward 序列完全一致 → 数值等价；
  - 墙钟对比 → 实测提速。
注意迭代耗时随训练进度变化（早期约 4.4s、收敛后约 2.3s @4096 envs），
所以对比必须同 iteration 数、同 seed，且结论要说明所处阶段。
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/repos/primebot_rl_mjlab")
PY = "/root/miniconda3/envs/q1-official/bin/python"

RE_ITER = re.compile(r"Learning iteration\s+(\d+)/")
RE_REWARD = re.compile(r"Mean reward:\s*([-\d.eE+]+)")
RE_ITERTIME = re.compile(r"Iteration time:\s*([\d.]+)s")


def run_once(tag: str, fork_src: str | None, args: argparse.Namespace) -> dict:
    env = dict(os.environ)
    if fork_src:
        env["PYTHONPATH"] = fork_src
    else:
        env.pop("PYTHONPATH", None)

    cmd = [
        PY, "scripts/train.py", args.task,
        "--agent.max-iterations", str(args.iters),
        "--env.scene.num-envs", str(args.num_envs),
        "--agent.logger", "tensorboard",
        "--motion-file", args.motion_file,
        "--agent.experiment-name", f"cmp_{tag}",
    ]
    print(f"── [{tag}] {args.num_envs} envs × {args.iters} iters"
          f"{'（fork + 补丁）' if fork_src else '（官方原版）'} …", flush=True)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-3000:] + "\n" + proc.stderr[-3000:] + "\n")
        raise RuntimeError(f"[{tag}] 训练失败（退出码 {proc.returncode}）")

    text = proc.stdout.replace("\r", "\n")
    rewards = [float(m) for m in RE_REWARD.findall(text)]
    iter_times = [float(m) for m in RE_ITERTIME.findall(text)]
    return {
        "tag": tag,
        "wall_s": round(wall, 2),
        "rewards": rewards,
        "iter_times": iter_times,
        "fork": fork_src is not None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="fork（优化补丁）vs 官方：等价性与提速")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--fork", default="/root/autodl-tmp/repos/forks/mjlab-opt")
    parser.add_argument("--repeat", type=int, default=1,
                        help="每个配置重复几次，取中位数（系统非逐位确定，单次样本不可信）")
    parser.add_argument("--control", action="store_true",
                        help="对照模式：两边都跑未打补丁的栈，用来量噪声底线")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    fork_src = str(Path(args.fork).resolve() / "src")
    if not Path(fork_src, "mjlab", "__init__.py").is_file():
        print(f"[ERROR] fork 路径不对: {fork_src}", file=sys.stderr)
        return 2

    import statistics

    def repeated(tag, src):
        runs = [run_once(f"{tag}{i}", src, args) for i in range(args.repeat)]
        # 取每次运行末尾若干次迭代耗时的中位数，避开启动开销
        tails = []
        for r in runs:
            t = r["iter_times"][-3:] or r["iter_times"]
            tails.extend(t)
        med = statistics.median(tails) if tails else 0.0
        return runs, med

    fork_path = None if args.control else fork_src
    official_runs, o_med = repeated("official", None)
    fork_runs, f_med = repeated("fork", fork_path)

    # ---- 数值等价 ----
    o_r = official_runs[0]["rewards"]
    f_r = fork_runs[0]["rewards"]
    n = min(len(o_r), len(f_r))
    identical = (o_r[:n] == f_r[:n])
    max_diff = 0.0
    if not identical and n:
        max_diff = max(abs(a - b) for a, b in zip(o_r[:n], f_r[:n]))

    # ---- 提速（中位数，避开启动与单次噪声） ----
    o_avg, f_avg = o_med, f_med

    print()
    print("=" * 70)
    print(f" 官方 vs fork（优化补丁）— {args.num_envs} envs × {args.iters} iters")
    print("=" * 70)
    o_wall = statistics.median(r["wall_s"] for r in official_runs)
    f_wall = statistics.median(r["wall_s"] for r in fork_runs)
    print(f"  官方  墙钟 {o_wall:>8.2f}s（中位）  迭代耗时 {o_avg:.3f}s（中位）")
    print(f"  fork  墙钟 {f_wall:>8.2f}s（中位）  迭代耗时 {f_avg:.3f}s（中位）")
    print(f"  迭代耗时变化 {(1 - f_avg / o_avg) * 100:+.1f}%"
          f"（{'提速' if f_avg < o_avg else '变慢/噪声'}）")
    print("-" * 70)
    print(f"  reward 序列长度 官方 {len(official_runs[0]['rewards'])} / "
          f"fork {len(fork_runs[0]['rewards'])}（各 {args.repeat} 次重复）")
    if identical:
        print(f"  [OK] 前 {n} 个 Mean reward 完全一致（逐位相同）")
    else:
        print(f"  [注] reward 序列不一致，最大差 {max_diff}")
        print(f"       这**不能**作为反对补丁的证据：本栈非逐位可复现——")
        print(f"       未打补丁跑两次同样会分歧（GPU 物理接触求解用并行归约，")
        print(f"       浮点求和顺序不固定）。用 --control 可复现该噪声底线。")
        print(f"       真正的等价证据是补丁写入 sim 的 ctrl 逐位相同，")
        print(f"       见 benchmark/verify_delay_sync_removal.py。")
    print("=" * 70)
    print("  注：迭代耗时随训练进度变化（早期约 4.4s、收敛后约 2.3s @4096 envs），")
    print("      以上是同 iteration 数、同 seed 的同期对比。")

    payload = {
        "num_envs": args.num_envs, "iters": args.iters,
        "repeat": args.repeat, "control_mode": args.control,
        "official": official_runs, "fork": fork_runs,
        "reward_identical": identical, "max_reward_diff": max_diff,
        "official_iter_time_avg": o_avg, "fork_iter_time_avg": f_avg,
        "speedup_pct": (1 - f_avg / o_avg) * 100 if o_avg else 0.0,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(__import__("json").dumps(payload, indent=2))
        print(f"\n报告已写入 {args.output}")
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
