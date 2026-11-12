"""拆解一次 env.step 的 CPU 时间花在哪，决定算子该写在哪。

训练日志里 collect 2.27s / learn 0.11s —— NPU 只占 4.6%，瓶颈全在 CPU 物理。
但"CPU 物理"是个黑箱：MjStep 占多少？Python/numpy 的 obs/reward 占多少？
如果后者占比高，那写向量化/triton 算子就有意义；如果前者占绝对多数，
再怎么优化算子也没用，得从物理本身想办法。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")

LIB = "/workspace/q1-ascend/data/q1_motions/q1_motion_library"


def bench(nenv: int = 36, steps: int = 40, reps: int = 3) -> None:
    import mujoco
    from q1_ascend.envs.tracking_env import Q1TrackingEnv

    env = Q1TrackingEnv(nenv=nenv, seed=0, start_mode="adaptive",
                        motion_library=LIB)
    env.reset_all()
    act = np.zeros((nenv, env.nu), dtype=np.float32)

    # 预热
    for _ in range(5):
        env.step(act)

    # --- 整体 step ---
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(steps):
            env.step(act)
        best = min(best, (time.perf_counter() - t0) / steps)
    print(f"整体 step:            {best*1000:7.2f} ms  ({nenv} env)")

    # --- 只跑物理（decimation 次 mj_step + mj_forward），不算 obs/reward ---
    dec = 10
    best_phys = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(steps):
            for i in range(nenv):
                d = env.datas[i]
                for _ in range(dec):
                    mujoco.mj_step(env.model, d)
        best_phys = min(best_phys, (time.perf_counter() - t0) / steps)
    print(f"  其中纯物理 mj_step: {best_phys*1000:7.2f} ms "
          f"({best_phys/best*100:.0f}% of step)")

    # --- obs 计算 ---
    best_obs = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(steps):
            env._obs()
        best_obs = min(best_obs, (time.perf_counter() - t0) / steps)
    print(f"  其中 _obs():        {best_obs*1000:7.2f} ms "
          f"({best_obs/best*100:.0f}% of step)")

    # --- _robot_state ---
    states = []
    best_rs = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(steps):
            states = [env._robot_state(env.datas[i], i) for i in range(nenv)]
        best_rs = min(best_rs, (time.perf_counter() - t0) / steps)
    print(f"  其中 _robot_state:  {best_rs*1000:7.2f} ms "
          f"({best_rs/best*100:.0f}% of step)")

    other = best - best_phys - best_obs - best_rs
    print(f"  其余（reward/reset/调度）: {max(other,0)*1000:7.2f} ms "
          f"({max(other,0)/best*100:.0f}% of step)")
    print()
    print(f"外推 2304 env / 64 worker（每 worker 36 env）：")
    print(f"  collect ≈ {best*1000/1000:.2f} s / 控制步 × 24 步 ≈ {best*24:.1f} s")


if __name__ == "__main__":
    bench()
