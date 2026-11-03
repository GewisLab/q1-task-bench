#!/usr/bin/env python3
"""逐个计时 Q1 的 5 个终止项，定位终止判定为何每次 48.7 ms。

profile_train.py 在打了同步补丁的 fork 上测得：终止判定占训练循环 36.6%
（48.74 ms/次 × 24 步 = 每迭代约 1.17 s），已超过优化后的 write_data_to_sim
成为新的头号热点。

Q1 的终止项（primebot_rl_mjlab tracking_env_cfg.py）：
  time_out / bad_anchor_pos_z_only / bad_anchor_ori /
  bad_motion_body_pos_z_only(即 ee_body_pos) / nan_term

其中 nan_term = NanGuard.detect_nans，要扫 qpos/qvel/qacc/qacc_warmstart/sensordata
五个张量，每个做 isnan().any() + isinf().any()；Q1 又开了 contact_sensor_maxmatch=500，
sensordata 可能很大——这是主要嫌疑，但要测了才算。

每项同时记墙钟与 CPU 时间，避免把 GPU 等待误判成自身开销。

用法：
    python benchmark/micro_bench_terminations.py --motion-file <q1_getUp.npz> \
        --num-envs 4096 [--iters 200] [--fork /root/autodl-tmp/repos/forks/mjlab-opt]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from protocol import setup_training_device  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="逐个计时 Q1 的终止项")
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fork", default=None,
                        help="可选：fork 的 src 路径（用 PYTHONPATH 遮蔽，测优化后的栈）")
    args = parser.parse_args()

    if args.fork:
        os.environ["PYTHONPATH"] = str(Path(args.fork).resolve() / "src")

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    os.chdir(repo)

    import torch
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.train import TrainConfig

    device = setup_training_device([args.gpu])
    print(f"[INFO] 设备 {device}；{args.num_envs} envs；每项 {args.iters} 次\n")

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=str(Path(args.motion_file).resolve()),
                  video=False, gpu_ids=[args.gpu])
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = 0
    cfg.agent.seed = 0

    from src.tasks.tracking.mdp import MotionCommandCfg
    motion_cmd = cfg.env.commands.get("motion")
    if isinstance(motion_cmd, MotionCommandCfg):
        motion_cmd.motion_file = str(Path(args.motion_file).resolve())

    env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    tm = env.termination_manager

    print("[结构] 终止项: " + ", ".join(
        f"{n}(time_out={c.time_out})" for n, c in zip(tm._term_names, tm._term_cfgs)))

    # sensordata 的实际形状——决定 nan_term 的工作量
    sd = env.sim.data.sensordata
    print(f"[结构] sensordata 形状 {tuple(sd.shape)}"
          f"（{sd.numel() / 1e6:.2f}M 元素/环境步）\n")

    def timed(fn):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        w0, c0 = time.perf_counter(), time.process_time()
        for _ in range(args.iters):
            fn()
        torch.cuda.synchronize()
        return ((time.perf_counter() - w0) / args.iters * 1000,
                (time.process_time() - c0) / args.iters * 1000)

    rows = [("termination_manager.compute() 整轮", tm.compute)]
    for name, cfg_term in zip(tm._term_names, tm._term_cfgs):
        fn = cfg_term.func
        params = dict(cfg_term.params)
        rows.append((f"  ├ {name}", lambda fn=fn, p=params: fn(env, **p)))

    # 单看 nan_term 扫的每个张量
    data = env.sim.data
    for attr in ("qpos", "qvel", "qacc", "qacc_warmstart", "sensordata"):
        t = getattr(data, attr)
        rows.append((f"      · isnan+isinf({attr}) {tuple(t.shape)}",
                     lambda t=t: (torch.isnan(t).any(dim=-1) | torch.isinf(t).any(dim=-1))))

    print("=" * 84)
    print(f" Q1 终止项逐个计时（{args.num_envs} envs）")
    print("=" * 84)
    print(f" {'项':<50}{'墙钟':>10}{'CPU':>10}")
    print("-" * 84)
    for label, fn in rows:
        wall, cpu = timed(fn)
        kind = "CPU 绑定" if cpu > wall * 0.7 else "在等 GPU"
        print(f" {label:<50}{wall:>7.3f}ms{cpu:>7.3f}ms  {kind}")
    print("=" * 84)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
