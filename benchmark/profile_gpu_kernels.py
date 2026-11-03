#!/usr/bin/env python3
"""用 PyTorch profiler 拿**真实 GPU kernel 时间**分布，判断还能不能优化。

前几轮的结论链：
  - 去掉 delay buffer 的两次同步后，迭代时间 -26.3%；
  - 之后 profile 把 36.6% 归给"终止判定"，但单独测那些终止项只要 1.195 ms——
    说明那是 CPU 阻塞等待前排队的物理步，循环已接近 GPU-bound。

既然是 GPU-bound，继续抠 Python 开销没意义，得看 GPU 时间具体花在哪。
本脚本跑几个迭代，按 CUDA kernel 汇总时间，输出 Top N。

注意：profiler 本身有开销，绝对值会偏高，但**相对分布**可信。

用法：
    python benchmark/profile_gpu_kernels.py --motion-file <q1_getUp.npz> \
        --num-envs 2048 --max-iterations 6 [--top 25] \
        [--fork /root/autodl-tmp/repos/forks/mjlab-opt]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from protocol import setup_training_device  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU kernel 时间分布")
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fork", default=None)
    parser.add_argument("--top", type=int, default=25)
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
    print(f"[INFO] 设备 {device}；{args.num_envs} envs；profile {args.max_iterations} 迭代\n")

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=str(Path(args.motion_file).resolve()),
                  video=False, gpu_ids=[args.gpu])
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = args.seed
    cfg.agent.seed = args.seed
    cfg.agent.logger = "tensorboard"
    cfg.agent.resume = False

    from src.tasks.tracking.mdp import MotionCommandCfg
    motion_cmd = cfg.env.commands.get("motion")
    if isinstance(motion_cmd, MotionCommandCfg):
        motion_cmd.motion_file = str(Path(args.motion_file).resolve())

    # 只建 env 直接 profile，不跑训练（profiler 开销大，跑训练纯属浪费）
    print("[INFO] 建 env 并直接做受控 kernel profile…")
    env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    n_act = env.action_manager.total_action_dim
    obs = env.reset()

    # 预热
    for _ in range(3):
        a = torch.zeros(env.num_envs, n_act, device=device)
        env.step(a)
    torch.cuda.synchronize()

    from torch.profiler import ProfilerActivity, profile

    n_steps = args.max_iterations * 24
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(n_steps):
            a = torch.zeros(env.num_envs, n_act, device=device)
            env.step(a)
        torch.cuda.synchronize()

    # 按 kernel 名汇总 CUDA 时间
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for evt in prof.key_averages():
        if evt.device_type == torch.autograd.DeviceType.CUDA or evt.self_device_time_total > 0:
            totals[evt.key] += evt.self_device_time_total
            counts[evt.key] += evt.count

    grand = sum(totals.values())
    print()
    print("=" * 92)
    print(f" GPU kernel 时间分布 — {args.num_envs} envs，{n_steps} 个 env step")
    print(f" 总 CUDA 时间 {grand / 1000:.1f} ms → 每 env step {grand / n_steps / 1000:.3f} ms")
    print("=" * 92)
    print(f" {'kernel':<58}{'总时间':>10}{'占比':>8}{'次数':>8}")
    print("-" * 92)
    for name, us in sorted(totals.items(), key=lambda kv: -kv[1])[: args.top]:
        print(f" {name[:56]:<58}{us / 1000:>8.1f}ms{us / grand * 100:>7.1f}%{counts[name]:>8}")
    print("=" * 92)
    print(" 注：profiler 有 overhead，绝对值偏高；相对分布可信。")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
