"""直接对比延迟查找的旧实现与向量化实现，target 序列必须逐位相同。

自洽性测试（同 seed 跑两次）只能证明确定性，证明不了跟旧代码等价。
这里把两种算法都手写一遍，喂同一段历史状态和同一组 lag，比对每个子步的 target。
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")

from q1_ascend.envs.tracking_env import DECIMATION  # noqa: E402

NU = 22


def old_algorithm(hist, ptr, filled, q_des, lags_step, group, nu_idx, L):
    """原实现：每子步两次 fancy indexing，边写边读。"""
    if not filled:
        hist[:, :] = q_des
        filled = True
    targets = []
    for k in range(DECIMATION):
        p_i = ptr
        hist[p_i] = q_des
        lag = lags_step[k][group]
        t = hist[(p_i - lag) % L, nu_idx]
        targets.append(t.copy())
        ptr = (p_i + 1) % L
    return np.array(targets), ptr


def new_algorithm(hist, ptr, filled, q_des, lags_step, group, nu_idx, L, dec_arange):
    """新实现：与 tracking_env.py 的向量化逻辑逐行对应。

    关键在 written 掩码：环回绕时子步 k 读的槽位可能是子步 k+1 才写的，
    那一刻原实现读到的是旧值，不是 q_des。
    """
    if not filled:
        hist[:, :] = q_des
        filled = True
    p0 = ptr
    ks = dec_arange
    lags_all = lags_step[:, group]
    rows = (p0 + ks[:, None] - lags_all) % L
    written = ((ks[:, None] - lags_all) % L) <= ks[:, None]
    old_vals = hist[rows, nu_idx]
    targets = np.where(written, q_des, old_vals)
    hist[(p0 + ks) % L] = q_des
    return targets.copy(), (p0 + DECIMATION) % L


def main() -> None:
    rng = np.random.default_rng(0)
    trials = 300
    max_diff = 0.0
    ptr_mismatch = 0
    for _ in range(trials):
        L = int(rng.integers(2, 15))                 # 环长（act_delay_max+1）
        # 组划分：随机把 22 个关节分到若干组
        n_groups = int(rng.integers(1, 6))
        group = rng.integers(0, n_groups, size=NU)
        nu_idx = np.arange(NU)
        dec_arange = np.arange(DECIMATION)
        hist_old = rng.standard_normal((L, NU))
        hist_new = hist_old.copy()
        ptr = int(rng.integers(0, L))
        filled = bool(rng.integers(0, 2))
        q_des = rng.standard_normal(NU)
        lags_step = rng.integers(0, L, size=(DECIMATION, n_groups))

        t_old, ptr_old = old_algorithm(hist_old, ptr, filled, q_des, lags_step,
                                       group, nu_idx, L)
        t_new, ptr_new = new_algorithm(hist_new, ptr, filled, q_des, lags_step,
                                       group, nu_idx, L, dec_arange)

        max_diff = max(max_diff, float(np.abs(t_old - t_new).max()))
        if ptr_old != ptr_new:
            ptr_mismatch += 1
        # 历史数组本身也必须一致（写入了同样的槽）
        if not np.array_equal(hist_old, hist_new):
            max_diff = max(max_diff, float(np.abs(hist_old - hist_new).max()))

    print(f"{trials} 组随机对照（环长 2-15、组数 1-5、随机历史与 lag）")
    print(f"  target 最大偏差: {max_diff:.3e}")
    print(f"  指针不一致次数: {ptr_mismatch}")
    print(f"  历史数组偏差已包含在上面")
    ok = max_diff == 0.0 and ptr_mismatch == 0
    print("PASS（逐位相同）" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
