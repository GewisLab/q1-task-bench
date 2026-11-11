"""训练入口：Q1 动作跟踪 PPO（原生 MuJoCo CPU 物理 + torch_npu 策略）。

设备由 `q1_ascend.devices.resolve_device_plan()` 决定，优先级：
`--device` 参数 > `PRIMEBOT_DEVICE` > `CUDA_VISIBLE_DEVICES` > `ASCEND_RT_VISIBLE_DEVICES` > cpu。
官方 mjlab 栈依赖 mujoco_warp 的 CUDA 后端，昇腾上跑不了，所以本机物理固定走
原生 MuJoCo 多进程，策略设备由上面的规则解析。

示例：
    PRIMEBOT_DEVICE=npu:0 python scripts/train.py --num-envs 2304 --workers 64 \
        --iterations 3000 --logdir logs/training
    python scripts/train.py --device cpu --num-envs 64 --workers 4 --iterations 5   # 冒烟
"""
from __future__ import annotations

import argparse

from q1_ascend.training.ppo import PPOConfig, train_ppo


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Q1 tracking policy (CPU physics + NPU policy)")
    ap.add_argument("--num-envs", type=int, default=2304,
                    help="并行环境总数（默认 2304，与 64 worker × 36 env 对应）")
    ap.add_argument("--workers", type=int, default=64,
                    help="物理 worker 进程数（40 核配额下实测 64≈96 最优）")
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--steps-per-env", type=int, default=24,
                    help="rsl_rl num_steps_per_env，与官方一致")
    ap.add_argument("--device", default=None,
                    help="策略设备，如 npu:0 / cuda:0 / cpu；缺省走设备解析规则")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logdir", default="logs/training")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--resume", default=None, help="checkpoint 路径，续训")
    ap.add_argument("--start-mode", default="adaptive",
                    choices=["adaptive", "uniform", "start"],
                    help="起始帧采样：adaptive=官方分箱，uniform=均匀，start=动作首帧")
    ap.add_argument("--no-obs-noise", action="store_true",
                    help="关闭观测高斯噪声（对标/调试用）")
    ap.add_argument("--act-delay-max", type=int, default=10,
                    help="执行器随机延迟上限（子步），0 关闭；与官方一致为 10")
    ap.add_argument("--hidden", default="512,256,128",
                    help="策略网络宽度，逗号分隔")
    ap.add_argument("--motion-library", default=None,
                    help="多动作库目录（build_motion_library.py 的产物）。"
                         "不给则走单文件路径 Q1_MOTION")
    args = ap.parse_args()

    hidden = tuple(int(x) for x in args.hidden.split(",") if x.strip())
    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_workers=args.workers,
        max_iterations=args.iterations,
        steps_per_env=args.steps_per_env,
        device=args.device,
        hidden=hidden,
        seed=args.seed,
        logdir=args.logdir,
        save_every=args.save_every,
        resume=args.resume,
        obs_noise=not args.no_obs_noise,
        act_delay_max=args.act_delay_max,
        start_mode=args.start_mode,
        motion_library=args.motion_library,
    )
    train_ppo(cfg)


if __name__ == "__main__":
    main()
