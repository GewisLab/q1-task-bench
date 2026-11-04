"""训练入口：Q1 动作跟踪 PPO（CPU 物理 + Ascend NPU 策略）。"""
from __future__ import annotations

import argparse

from q1_ascend.training.ppo import PPOConfig, train_ppo


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Q1 tracking policy on Ascend NPU")
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--steps-per-env", type=int, default=24)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logdir", default="logs/training")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_workers=args.workers,
        max_iterations=args.iterations,
        steps_per_env=args.steps_per_env,
        device=args.device,
        seed=args.seed,
        logdir=args.logdir,
        resume=args.resume,
    )
    train_ppo(cfg)


if __name__ == "__main__":
    main()
