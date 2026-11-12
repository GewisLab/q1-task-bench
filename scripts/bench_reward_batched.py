"""测"把 per-env reward 循环改成批量算子"能赚多少。

背景：profile 显示 step 里 43% 是真物理、24% 是 Python 循环开销，reward 就在
后者里。现在是 36 个环境各算一遍（每遍 ~30 个小 numpy op），如果堆成
(36, 14, ...) 的批量数组一次算完，Python 派发从 36×30 次降到 30 次。

顺带比较 CPU 批量 vs NPU（triton）批量——后者要多付 H2D/D2H，
在本项目批量下大概率不划算，用数据说话。
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")

R_STD = {
    "root_pos": 0.3, "root_ori": 0.5, "body_pos": 0.25,
    "body_ori": 0.4, "body_lin_vel": 1.0, "body_ang_vel": 3.0,
}
NB = 14


def make_data(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return dict(
        ref_pos=rng.standard_normal((n, NB, 3)),
        ref_quat=rng.standard_normal((n, NB, 4)),
        ref_lin=rng.standard_normal((n, NB, 3)),
        ref_ang=rng.standard_normal((n, NB, 3)),
        rob_pos=rng.standard_normal((n, NB, 3)),
        rob_quat=rng.standard_normal((n, NB, 4)),
        rob_lin=rng.standard_normal((n, NB, 3)),
        rob_ang=rng.standard_normal((n, NB, 3)),
        anchor_ref=rng.standard_normal((n, 3)),
        anchor_rob=rng.standard_normal((n, 3)),
        grav_ref=rng.standard_normal((n, 3)),
        grav_rob=rng.standard_normal((n, 3)),
    )


def reward_per_env(d: dict) -> np.ndarray:
    """当前实现：逐环境循环。"""
    n = d["ref_pos"].shape[0]
    out = np.zeros(n)
    for i in range(n):
        e_bp = ((d["ref_pos"][i] - d["rob_pos"][i]) ** 2).sum(-1).mean()
        dots = (d["ref_quat"][i] * d["rob_quat"][i]).sum(-1)
        errs = 2.0 * np.arccos(np.abs(dots).clip(0.0, 1.0))
        e_bo = (errs * errs).mean()
        e_lv = ((d["ref_lin"][i] - d["rob_lin"][i]) ** 2).sum(-1).mean()
        e_av = ((d["ref_ang"][i] - d["rob_ang"][i]) ** 2).sum(-1).mean()
        e_rp = ((d["anchor_ref"][i] - d["anchor_rob"][i]) ** 2).sum()
        out[i] = (np.exp(-e_bp / R_STD["body_pos"] ** 2)
                  + np.exp(-e_bo / R_STD["body_ori"] ** 2)
                  + np.exp(-e_lv / R_STD["body_lin_vel"] ** 2)
                  + np.exp(-e_av / R_STD["body_ang_vel"] ** 2)
                  + np.exp(-e_rp / R_STD["root_pos"] ** 2))
    return out


def reward_batched(d: dict) -> np.ndarray:
    """批量版：一次算完所有环境。"""
    e_bp = ((d["ref_pos"] - d["rob_pos"]) ** 2).sum(-1).mean(-1)
    dots = (d["ref_quat"] * d["rob_quat"]).sum(-1)
    errs = 2.0 * np.arccos(np.abs(dots).clip(0.0, 1.0))
    e_bo = (errs * errs).mean(-1)
    e_lv = ((d["ref_lin"] - d["rob_lin"]) ** 2).sum(-1).mean(-1)
    e_av = ((d["ref_ang"] - d["rob_ang"]) ** 2).sum(-1).mean(-1)
    e_rp = ((d["anchor_ref"] - d["anchor_rob"]) ** 2).sum(-1)
    return (np.exp(-e_bp / R_STD["body_pos"] ** 2)
            + np.exp(-e_bo / R_STD["body_ori"] ** 2)
            + np.exp(-e_lv / R_STD["body_lin_vel"] ** 2)
            + np.exp(-e_av / R_STD["body_ang_vel"] ** 2)
            + np.exp(-e_rp / R_STD["root_pos"] ** 2))


def bench(fn, d, reps=200):
    fn(d)
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(d)
        best = min(best, (time.perf_counter() - t0) / reps)
    return best


def main() -> None:
    for n in (36, 144, 2304):
        d = make_data(n)
        a = bench(reward_per_env, d)
        b = bench(reward_batched, d)
        err = float(np.abs(reward_per_env(d) - reward_batched(d)).max())
        print(f"n={n:5d}  per-env {a*1e6:9.1f} us  批量 {b*1e6:9.1f} us  "
              f"加速 {a/b:5.2f}x  最大偏差 {err:.2e}")
    print()
    print("外推：一个 worker 36 env，每控制步算一次 reward")
    d = make_data(36)
    a = bench(reward_per_env, d)
    b = bench(reward_batched, d)
    print(f"  每步省 {(a-b)*1000:.2f} ms；24 步/迭代 × 64 worker 并行 → "
          f"每迭代省约 {(a-b)*24:.1f} ms")


if __name__ == "__main__":
    main()
