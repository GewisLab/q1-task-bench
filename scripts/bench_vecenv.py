"""基准：固定 2304 环境，扫 (worker 数, 每 worker 环境数) 找最高 collect 吞吐。

为什么值得扫
------------
训练 93% 的时间在 collect，而 collect 是"每 worker 36 个环境 × 24 步"。
两个可调量：worker 数（进程数，决定并行度也决定 barrier 同步成本）和
每 worker 环境数（决定进程内 Python 开销的摊销）。当前 64×36 是历史经验值，
但 env 已经优化过（-8.6%），最优点可能变了。

用法：python3 bench_vecenv.py [总环境数] [步数]
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")

import numpy as np  # noqa: E402

from q1_ascend.envs.vec_env import MultiProcessVecEnv  # noqa: E402

LIB = "/workspace/q1-ascend/data/q1_motions/q1_motion_library_full"
TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 2304
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30


def run(num_envs: int, workers: int, steps: int) -> tuple[float, float]:
    """返回 (每控制步秒数, env-step/秒)。"""
    env = MultiProcessVecEnv(num_envs=num_envs, num_workers=workers, seed=0,
                             obs_noise=True, act_delay_max=10,
                             start_mode="adaptive", motion_library=LIB)
    try:
        env.reset()
        rng = np.random.default_rng(0)
        acts = (rng.standard_normal((num_envs, 22)) * 0.3).astype(np.float32)
        for _ in range(5):                     # 预热
            env.step(acts)
        best = 1e9
        for _ in range(2):
            t0 = time.perf_counter()
            for _ in range(steps):
                env.step(acts)
            best = min(best, (time.perf_counter() - t0) / steps)
        return best, num_envs / best
    finally:
        env.close()


def main() -> None:
    print(f"总环境 {TOTAL}，每配置跑 {STEPS} 步（取两次较少者）\n")
    print(f"{'worker':>7} {'env/worker':>11} {'ms/步':>9} {'env-step/s':>12}")
    print("-" * 44)
    results = []
    for workers in (40, 48, 56, 64, 80, 96):
        if TOTAL % workers:
            continue
        per = TOTAL // workers
        try:
            ms, sps = run(TOTAL, workers, STEPS)
        except Exception as e:  # noqa: BLE001
            print(f"{workers:>7} {per:>11}  失败: {e}")
            continue
        results.append((workers, per, ms, sps))
        print(f"{workers:>7} {per:>11} {ms*1000:>9.1f} {sps:>12,.0f}", flush=True)
    if not results:
        return
    best = max(results, key=lambda r: r[3])
    print("-" * 44)
    print(f"最优：{best[0]} worker × {best[1]} env → {best[3]:,.0f} env-step/s"
          f"（{best[2]*1000:.1f} ms/步）")
    cur = [r for r in results if r[0] == 64]
    if cur:
        cur = cur[0]
        print(f"当前 64×36：{cur[3]:,.0f} env-step/s → 提升 "
              f"{(best[3]/cur[3]-1)*100:+.1f}%")


if __name__ == "__main__":
    main()
