"""Command-line entry point for Q1 PPO training."""

from __future__ import annotations

import argparse

from .ppo import PPOConfig, train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Q1 tracking policy (CPU physics + NPU policy)"
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=2304,
        help="并行环境总数",
    )
    parser.add_argument(
        "--workers",
        default="auto",
        help="物理 worker 进程数；auto 表示真实短程标定",
    )
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--steps-per-env", type=int, default=24)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--backend", choices=("native", "mjlab"), default="native"
    )
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--motion-file", default=None)
    parser.add_argument("--official-stack", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logdir", default="logs/training")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--start-mode",
        choices=("adaptive", "uniform", "start"),
        default="adaptive",
    )
    parser.add_argument("--no-obs-noise", action="store_true")
    parser.add_argument("--act-delay-max", type=int, default=10)
    parser.add_argument("--action-clip", type=float, default=None)
    parser.add_argument("--reward-clip", type=float, default=None)
    parser.add_argument(
        "--gae-backend", choices=("auto", "torch", "triton"), default="auto"
    )
    parser.add_argument("--profile-rollout", action="store_true")
    parser.add_argument("--post-devices", default=None)
    parser.add_argument("--post-mode", choices=("worker", "main"), default="worker")
    parser.add_argument("--physics-backend", choices=("python", "cpp"), default="python")
    parser.add_argument("--cpp-threads", type=int, default=8)
    parser.add_argument("--recalibrate-workers", action="store_true")
    parser.add_argument("--hidden", default="512,256,128")
    parser.add_argument("--motion-library", default=None)
    args = parser.parse_args()

    workers: int | str
    if args.workers == "auto":
        workers = "auto"
    else:
        workers = int(args.workers)
        if workers < 1:
            parser.error("--workers 必须 >= 1 或为 auto")

    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_workers=workers,
        max_iterations=args.iterations,
        steps_per_env=args.steps_per_env,
        device=args.device,
        hidden=tuple(int(x) for x in args.hidden.split(",") if x.strip()),
        seed=args.seed,
        logdir=args.logdir,
        save_every=args.save_every,
        resume=args.resume,
        obs_noise=not args.no_obs_noise,
        act_delay_max=args.act_delay_max,
        clip_actions=args.action_clip,
        reward_clip=args.reward_clip,
        gae_backend=args.gae_backend,
        profile_rollout=args.profile_rollout,
        post_devices=args.post_devices.split(",") if args.post_devices else None,
        post_mode=args.post_mode,
        physics_backend=args.physics_backend,
        cpp_threads=args.cpp_threads,
        recalibrate_workers=args.recalibrate_workers,
        start_mode=args.start_mode,
        motion_library=args.motion_library,
        backend=args.backend,
        sim_device=args.sim_device,
        official_stack=args.official_stack,
        motion_file=args.motion_file,
    )
    train_ppo(cfg)


if __name__ == "__main__":
    main()
