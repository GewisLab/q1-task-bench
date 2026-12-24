"""CPU and Native MuJoCo reference implementations for Q1 physics operators."""

from __future__ import annotations

from typing import Any

import numpy as np

from .topology import (
    JOINT_FREE,
    JOINT_HINGE,
    JOINT_SLIDE,
    Q1_NQ,
    Q1_NV,
    Q1Topology,
)


def _quat_mul_np(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(qa, -1, 0)
    bw, bx, by, bz = np.moveaxis(qb, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _quat_apply_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _quat_normalize_np(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def batched_fk_cpu(qpos: np.ndarray, topology: Q1Topology) -> np.ndarray:
    """FP32 NumPy FK reference for a batch of Q1 configurations."""
    qpos = np.asarray(qpos, dtype=np.float32)
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {qpos.shape}")
    n = qpos.shape[0]
    poses = np.empty((n, topology.num_bodies, 7), dtype=np.float32)
    identity = np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 4))

    for i in range(topology.num_bodies):
        parent = topology.parents[i]
        if parent < 0:
            parent_pos = np.zeros((n, 3), dtype=np.float32)
            parent_quat = identity
        else:
            parent_pos = poses[:, parent, :3]
            parent_quat = poses[:, parent, 3:7]
        pos = parent_pos + _quat_apply_np(parent_quat, topology.body_pos[i])
        quat = _quat_normalize_np(_quat_mul_np(parent_quat, topology.body_quat[i]))
        joint_type = topology.joint_types[i]
        address = topology.qpos_addresses[i]
        if joint_type == JOINT_FREE:
            pos = qpos[:, address : address + 3].copy()
            quat = _quat_normalize_np(qpos[:, address + 3 : address + 7].copy())
        elif joint_type == JOINT_HINGE:
            angle = qpos[:, address : address + 1]
            pos = pos + _quat_apply_np(quat, topology.joint_anchors[i])
            half = angle * 0.5
            axis_quat = np.concatenate(
                (np.cos(half), topology.joint_axes[i] * np.sin(half)), axis=-1
            ).astype(np.float32)
            quat = _quat_normalize_np(_quat_mul_np(quat, axis_quat))
        elif joint_type == JOINT_SLIDE:
            pos = pos + _quat_apply_np(
                quat, topology.joint_axes[i] * qpos[:, address : address + 1]
            )
        poses[:, i, :3] = pos
        poses[:, i, 3:7] = quat
    return poses


def batched_fk_mujoco(
    model: Any,
    body_ids: tuple[int, ...],
    qpos: np.ndarray,
) -> np.ndarray:
    """Authoritative Native MuJoCo FK reference."""
    import mujoco

    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {qpos.shape}")
    data = mujoco.MjData(model)
    poses = np.empty((qpos.shape[0], len(body_ids), 7), dtype=np.float64)
    for i, configuration in enumerate(qpos):
        data.qpos[:] = configuration
        mujoco.mj_kinematics(model, data)
        poses[i, :, :3] = data.xpos[list(body_ids)]
        poses[i, :, 3:7] = data.xquat[list(body_ids)]
    return poses


def explicit_integrate_positions_cpu(
    qpos: np.ndarray,
    qvel: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Explicit free-base/hinge position integration; qvel is unchanged."""
    qpos = np.asarray(qpos, dtype=np.float32)
    qvel = np.asarray(qvel, dtype=np.float32)
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {qpos.shape}")
    if qvel.shape != (qpos.shape[0], Q1_NV):
        raise ValueError(f"qvel 必须为 (N,{Q1_NV})，实际 {qvel.shape}")
    if not np.isfinite(dt) or dt < 0:
        raise ValueError("dt 必须为有限非负数")
    result = qpos.copy()
    result[:, :3] += qvel[:, :3] * dt
    omega = qvel[:, 3:6]
    speed = np.linalg.norm(omega, axis=-1)
    scale = np.full_like(speed, 0.5 * dt)
    nonzero = speed > 1e-8
    scale[nonzero] = np.sin(speed[nonzero] * dt * 0.5) / speed[nonzero]
    delta = np.concatenate(
        (np.cos(speed * dt * 0.5)[:, None], omega * scale[:, None]), axis=-1
    ).astype(np.float32)
    result[:, 3:7] = _quat_normalize_np(_quat_mul_np(qpos[:, 3:7], delta))
    result[:, 7:29] += qvel[:, 6:28] * dt
    return result


def rnea_mujoco(
    model: Any,
    qpos: np.ndarray,
    qvel: np.ndarray,
    qacc: np.ndarray,
) -> np.ndarray:
    """Authoritative MuJoCo RNEA result, including inertia and bias terms."""
    import mujoco

    qpos = np.asarray(qpos, dtype=np.float64)
    qvel = np.asarray(qvel, dtype=np.float64)
    qacc = np.asarray(qacc, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {qpos.shape}")
    if qvel.shape != (qpos.shape[0], Q1_NV) or qacc.shape != qvel.shape:
        raise ValueError("qvel/qacc 必须为 (N,nv)")
    data = mujoco.MjData(model)
    result = np.zeros_like(qacc)
    for i in range(qpos.shape[0]):
        data.qpos[:] = qpos[i]
        data.qvel[:] = qvel[i]
        mujoco.mj_forward(model, data)
        data.qacc[:] = qacc[i]
        mujoco.mj_rne(model, data, 1, result[i])
    return result


def mass_matrix_mujoco(model: Any, qpos: np.ndarray) -> np.ndarray:
    """Authoritative dense mass matrix from MuJoCo CRBA."""
    import mujoco

    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {qpos.shape}")
    data = mujoco.MjData(model)
    result = np.zeros((qpos.shape[0], Q1_NV, Q1_NV), dtype=np.float64)
    for i in range(qpos.shape[0]):
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        mujoco.mj_makeM(model, data)
        mujoco.mj_fullM(model, result[i], data.qM)
    return result


def jacobian_mujoco(
    model: Any,
    body_ids: tuple[int, ...],
    qpos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Authoritative world-frame body-origin Jacobians."""
    import mujoco

    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {qpos.shape}")
    data = mujoco.MjData(model)
    jacp = np.zeros((qpos.shape[0], len(body_ids), 3, Q1_NV), dtype=np.float64)
    jacr = np.zeros_like(jacp)
    for i in range(qpos.shape[0]):
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        for j, body_id in enumerate(body_ids):
            mujoco.mj_jacBody(model, data, jacp[i, j], jacr[i, j], body_id)
    return jacp, jacr
