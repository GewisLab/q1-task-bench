#!/usr/bin/env python3
"""启元 Q1 闪身步（shanshen）动作跟踪 NPU 训练入口。

参考动作来自一段普通抖音舞蹈视频，经 GVHMR 三维姿态估计 → GMR 重定向 →
mjlab 50fps 标准 npz 的链路得到（生成方法见 docs/shanshen_runbook.md）。

要点：
  - Q1_MOTION 是 tracking_env 在 import 时读取的模块级变量，因此必须在
    import q1_ascend 之前根据 --motion 写入 os.environ；
  - 物理仿真（原生 MuJoCo 多进程）保留在 CPU，PPO 策略经 torch_npu 上 NPU；
  - 多进程 spawn 要求本脚本始终通过 if __name__ == "__main__" 入口运行。

用法：
    python benchmark/run_shanshen_npu.py \
        --motion /mnt/workspace/motions/q1_shanshen_mjlab.npz \
        --num-envs 1024 --workers 32 --iterations 3000 --device npu:0
"""
from __future__ import annotations

import argparse
import os
import pathlib

# Q1_MOTION 必须在 import q1_ascend 之前设置，下面先解析参数再导入。
DEFAULT_MOTION = "/mnt/workspace/motions/q1_shanshen_mjlab.npz"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Train Q1 shanshen (side-step) tracking policy on Ascend NPU")
    ap.add_argument("--motion", default=DEFAULT_MOTION,
                    help="闪身步 50fps mjlab npz 路径（生成方法见 docs/shanshen_runbook.md）")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=32,
                    help="多进程 worker 数，需能整除 num-envs")
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--steps-per-env", type=int, default=24)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logdir", default="logs/shanshen-full")
    ap.add_argument("--save-every", type=int, default=50)
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    motion_path = pathlib.Path(args.motion)
    if not motion_path.is_file():
        raise FileNotFoundError(
            f"找不到闪身步动作文件 {motion_path}，请先按 docs/shanshen_runbook.md "
            "生成或上传 npz。")
    if args.num_envs % args.workers != 0:
        raise ValueError(
            f"num-envs({args.num_envs}) 必须能被 workers({args.workers}) 整除。")

    # 必须在 import q1_ascend 之前设置，tracking_env 在导入时读取该变量。
    os.environ["Q1_MOTION"] = str(motion_path.resolve())

    from q1_ascend.training.ppo import PPOConfig, train_ppo  # noqa: E402

    cfg = PPOConfig(
        num_envs=args.num_envs,
        num_workers=args.workers,
        max_iterations=args.iterations,
        steps_per_env=args.steps_per_env,
        device=args.device,
        seed=args.seed,
        logdir=args.logdir,
        save_every=args.save_every,
    )
    print("[RUNDIR]", train_ppo(cfg), flush=True)


if __name__ == "__main__":
    main()
