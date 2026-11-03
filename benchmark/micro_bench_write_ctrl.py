#!/usr/bin/env python3
"""微基准：定位 `scene.write_data_to_sim()` 为什么慢（6.6 ms/次）。

profile_train.py 把它标成训练循环里最大的一块（约 32%），但它内部只有一次
索引赋值 `data.ctrl[env_ids, ids] = ctrl`（mjlab/entity/data.py:203）。
两种可能，结论完全不同：

  A. 纯 Python/发射开销 → 优化方向是减少每步调用次数或合并写入；
  B. 它是隐式同步点 → 那 6.6 ms 其实是"等 GPU 把之前排队的物理/奖励跑完"，
     真实瓶颈在别处，优化 write_data_to_sim 本身没用。

判别方法：在调用前显式 `torch.cuda.synchronize()`。
  - 若显式同步后它的耗时大幅下降 → 情况 B（它在替别人的时间背锅）；
  - 若基本不变 → 情况 A（它自己就是瓶颈）。

同时对照 `sim.step()`（被 CUDA Graph 包着，发射极便宜）与一次纯 torch 索引赋值，
给出标尺。

用法：
    python benchmark/micro_bench_write_ctrl.py --num-envs 512 [--iters 200]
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
    parser = argparse.ArgumentParser(description="write_data_to_sim 微基准")
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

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
    print(f"[INFO] 设备 {device}；{args.num_envs} envs；每项 {args.iters} 次")

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=str(Path(args.motion_file).resolve()),
                  video=False, gpu_ids=[args.gpu])
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = 0
    cfg.agent.seed = 0

    # tracking 任务的 motion_file 要灌进 command 配置——这一步官方是在
    # run_train() 里做的（scripts/train.py:119-121），直接建环境必须自己补。
    from src.tasks.tracking.mdp import MotionCommandCfg
    motion_cmd = cfg.env.commands.get("motion")
    if isinstance(motion_cmd, MotionCommandCfg):
        motion_cmd.motion_file = str(Path(args.motion_file).resolve())

    env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    scene = env.scene
    ent = next(iter(scene._entities.values()))
    data = ent.data

    def bench(label: str, fn, sync_first: bool) -> float:
        # 预热
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            if sync_first:
                torch.cuda.synchronize()
            fn()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / args.iters
        print(f"  {label:<44}{dt * 1000:>9.3f} ms/次")
        return dt

    print()
    print("=" * 66)
    print(" write_data_to_sim 归因实验")
    print("=" * 66)

    # 1) 原样测（profile 里量到的就是这个）
    t_raw = bench("scene.write_data_to_sim() 原样", scene.write_data_to_sim, False)
    # 2) 每次调用前先同步：若耗时骤降，说明它在替 GPU 排队背锅
    t_sync = bench("scene.write_data_to_sim() 前先 synchronize",
                   scene.write_data_to_sim, True)
    # 3) 只做最内层的索引赋值（去掉外层 Python 调用链）
    ctrl_ids = ent.indexing.ctrl_ids
    t_index = bench("裸索引赋值 data.ctrl[:, ids] = ctrl",
                    lambda: data.data.ctrl.__setitem__((slice(None), ctrl_ids),
                                                       data.joint_pos_target[:, ctrl_ids]),
                    False)
    # 4) 物理步（CUDA Graph）作为对照
    t_phys = bench("sim.step()（CUDA Graph 内）", env.sim.step, False)

    print("-" * 66)
    print(f"  原样 {t_raw * 1000:.3f} ms；先同步 {t_sync * 1000:.3f} ms "
          f"（差 {abs(t_raw - t_sync) * 1000:.3f} ms）")
    if t_sync < t_raw * 0.6:
        print("  判定：**情况 B**——write_data_to_sim 是隐式同步点，")
        print("        那 6.6 ms 主要是等 GPU 跑完之前排队的物理/奖励，")
        print("        瓶颈不在它本身，优化它收效有限。")
    else:
        print("  判定：**情况 A**——write_data_to_sim 自身就是瓶颈，")
        print("        值得优化（减少调用次数 / 合并写入 / 避开高级索引）。")
    print(f"  裸索引赋值 {t_index * 1000:.3f} ms vs 外层调用链 "
          f"{t_raw * 1000:.3f} ms → Python 外层开销 "
          f"{(t_raw - t_index) * 1000:.3f} ms")
    print(f"  物理步 {t_phys * 1000:.3f} ms（CUDA Graph 发射）")
    print("=" * 66)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
