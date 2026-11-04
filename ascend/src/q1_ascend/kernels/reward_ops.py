"""仿真侧奖励计算的 Ascend Triton 融合算子（实验性）。

物理仍由 MuJoCo 在 CPU 上算；这里把每个控制步的 body 位姿奖励
（位置误差项 + 朝向误差项）融合成一个 NPU kernel，减少 Python/NumPy
的逐环境开销。是否启用由基准测试决定（见 benchmark_reward_ops）。

公式与 CPU 实现一致：
    body_pos = exp(-mean_b ||p_rel_b - p_robot_b||² / std_pos²)
    body_ori = exp(-mean_b quat_err(q_rel_b, q_robot_b)² / std_ori²)
    quat_err = 2 * acos(|dot(q1, q2)|)
"""
from __future__ import annotations

import numpy as np

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cann import libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _body_pose_rewards_kernel(
        p_rel_ptr, p_rob_ptr, q_rel_ptr, q_rob_ptr,
        out_pos_ptr, out_ori_ptr,
        inv_std_pos2, inv_std_ori2,
        B: tl.constexpr,
    ):
        e = tl.program_id(0)
        i3 = tl.arange(0, 4)
        i4 = tl.arange(0, 4)
        mask3 = i3 < 3

        acc_pos = 0.0
        acc_ori = 0.0
        for b in tl.static_range(B):
            bp = e * B * 3 + b * 3
            bq = e * B * 4 + b * 4

            d = tl.load(p_rel_ptr + bp + i3, mask=mask3, other=0.0) - \
                tl.load(p_rob_ptr + bp + i3, mask=mask3, other=0.0)
            acc_pos += tl.sum(d * d, axis=0)

            qa = tl.load(q_rel_ptr + bq + i4)
            qb = tl.load(q_rob_ptr + bq + i4)
            dot = tl.sum(qa * qb, axis=0)
            dot = tl.minimum(tl.maximum(tl.abs(dot), 0.0), 1.0)
            ang = 2.0 * libdevice.acos(dot)
            acc_ori += ang * ang

        mean_pos = acc_pos / B
        mean_ori = acc_ori / B
        tl.store(out_pos_ptr + e, tl.exp(-mean_pos * inv_std_pos2))
        tl.store(out_ori_ptr + e, tl.exp(-mean_ori * inv_std_ori2))


def reward_body_pose_npu(
    p_rel: np.ndarray,
    p_robot: np.ndarray,
    q_rel: np.ndarray,
    q_robot: np.ndarray,
    std_pos: float = 0.3,
    std_ori: float = 0.4,
    device: str = "npu:0",
) -> tuple[np.ndarray, np.ndarray]:
    """NPU 侧融合计算 body 位置/朝向奖励项。输入形状 (N, B, 3/4)。"""
    if not HAS_TRITON:
        raise RuntimeError("triton 未安装")
    import torch
    import torch_npu  # noqa: F401

    n, b = p_rel.shape[0], p_rel.shape[1]
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
    p_rel_t, p_rob_t = t(p_rel), t(p_robot)
    q_rel_t, q_rob_t = t(q_rel), t(q_robot)
    out_pos = torch.empty(n, dtype=torch.float32, device=device)
    out_ori = torch.empty(n, dtype=torch.float32, device=device)

    _body_pose_rewards_kernel[(n,)](
        p_rel_t, p_rob_t, q_rel_t, q_rob_t, out_pos, out_ori,
        1.0 / std_pos ** 2, 1.0 / std_ori ** 2, B=b,
    )
    torchnpu = __import__("torch_npu")
    torchnpu.npu.synchronize()
    return out_pos.cpu().numpy(), out_ori.cpu().numpy()


if HAS_TRITON:

    @triton.jit
    def _body_pose_rewards_packed_kernel(
        buf_ptr, out_ptr,
        inv_std_pos2, inv_std_ori2,
        B: tl.constexpr,
    ):
        """输入打包为 (N, B*14)：p_rel(B*3) | p_rob(B*3) | q_rel(B*4) | q_rob(B*4)。"""
        e = tl.program_id(0)
        base = e * B * 14
        i3 = tl.arange(0, 4)
        i4 = tl.arange(0, 4)
        mask3 = i3 < 3

        off_p_rel = base
        off_p_rob = base + B * 3
        off_q_rel = base + B * 6
        off_q_rob = base + B * 10

        acc_pos = 0.0
        acc_ori = 0.0
        for b in tl.static_range(B):
            d = tl.load(buf_ptr + off_p_rel + b * 3 + i3, mask=mask3, other=0.0) - \
                tl.load(buf_ptr + off_p_rob + b * 3 + i3, mask=mask3, other=0.0)
            acc_pos += tl.sum(d * d, axis=0)

            qa = tl.load(buf_ptr + off_q_rel + b * 4 + i4)
            qb = tl.load(buf_ptr + off_q_rob + b * 4 + i4)
            dot = tl.sum(qa * qb, axis=0)
            dot = tl.minimum(tl.maximum(tl.abs(dot), 0.0), 1.0)
            ang = 2.0 * libdevice.acos(dot)
            acc_ori += ang * ang

        mean_pos = acc_pos / B
        mean_ori = acc_ori / B
        tl.store(out_ptr + e * 2, tl.exp(-mean_pos * inv_std_pos2))
        tl.store(out_ptr + e * 2 + 1, tl.exp(-mean_ori * inv_std_ori2))


def reward_body_pose_npu_packed(
    p_rel: np.ndarray,
    p_robot: np.ndarray,
    q_rel: np.ndarray,
    q_robot: np.ndarray,
    std_pos: float = 0.3,
    std_ori: float = 0.4,
    device: str = "npu:0",
) -> tuple[np.ndarray, np.ndarray]:
    """打包版：一次 H2D + 一次 D2H。"""
    import torch
    import torch_npu  # noqa: F401

    n, b = p_rel.shape[0], p_rel.shape[1]
    packed = np.concatenate(
        [p_rel.reshape(n, -1), p_robot.reshape(n, -1),
         q_rel.reshape(n, -1), q_robot.reshape(n, -1)], axis=1
    ).astype(np.float32, copy=False)
    buf = torch.as_tensor(np.ascontiguousarray(packed), device=device)
    out = torch.empty((n, 2), dtype=torch.float32, device=device)
    _body_pose_rewards_packed_kernel[(n,)](
        buf, out, 1.0 / std_pos ** 2, 1.0 / std_ori ** 2, B=b,
    )
    torch_npu.npu.synchronize()
    res = out.cpu().numpy()
    return res[:, 0].copy(), res[:, 1].copy()


def reward_body_pose_cpu(
    p_rel: np.ndarray,
    p_robot: np.ndarray,
    q_rel: np.ndarray,
    q_robot: np.ndarray,
    std_pos: float = 0.3,
    std_ori: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """CPU/NumPy 参考实现（与 kernel 一致）。"""
    e_pos = np.sum((p_rel - p_robot) ** 2, axis=-1).mean(-1)
    dot = np.clip(np.abs(np.sum(q_rel * q_robot, axis=-1)), 0.0, 1.0)
    ang = 2.0 * np.arccos(dot)
    e_ori = (ang ** 2).mean(-1)
    return np.exp(-e_pos / std_pos ** 2), np.exp(-e_ori / std_ori ** 2)


def benchmark_reward_ops(n_envs: int = 2304, b: int = 14, iters: int = 50) -> dict:
    """对比 CPU 与 NPU 单步耗时（含 H2D/D2H）。"""
    import time

    rng = np.random.default_rng(0)
    p_rel = rng.standard_normal((n_envs, b, 3)).astype(np.float32)
    p_robot = p_rel + rng.standard_normal((n_envs, b, 3)).astype(np.float32) * 0.05
    q_rel = rng.standard_normal((n_envs, b, 4)).astype(np.float32)
    q_rel /= np.linalg.norm(q_rel, axis=-1, keepdims=True)
    q_robot = q_rel + rng.standard_normal((n_envs, b, 4)).astype(np.float32) * 0.02
    q_robot /= np.linalg.norm(q_robot, axis=-1, keepdims=True)

    cpu_pos, cpu_ori = reward_body_pose_cpu(p_rel, p_robot, q_rel, q_robot)
    npu_pos, npu_ori = reward_body_pose_npu(p_rel, p_robot, q_rel, q_robot)
    err = float(np.max(np.abs(cpu_pos - npu_pos)) + np.max(np.abs(cpu_ori - npu_ori)))

    t0 = time.perf_counter()
    for _ in range(iters):
        reward_body_pose_cpu(p_rel, p_robot, q_rel, q_robot)
    cpu_ms = (time.perf_counter() - t0) / iters * 1000

    t0 = time.perf_counter()
    for _ in range(iters):
        reward_body_pose_npu(p_rel, p_robot, q_rel, q_robot)
    npu_ms = (time.perf_counter() - t0) / iters * 1000

    return {"max_abs_err": err, "cpu_ms": cpu_ms, "npu_ms": npu_ms,
            "speedup": cpu_ms / npu_ms if npu_ms > 0 else float("nan")}


if __name__ == "__main__":
    print(benchmark_reward_ops())