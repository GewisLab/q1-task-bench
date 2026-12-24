"""Quaternion and reference-frame math shared by Q1 environments."""

from __future__ import annotations

import mujoco
import numpy as np

GRAVITY_W = np.array([0.0, 0.0, -1.0])


def quat_mul_batch(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """批量 Hamilton 乘积，qa 可为 (4,) 或 (B,4)，qb 为 (B,4)。"""
    a = np.broadcast_to(qa, qb.shape)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = qb[..., 0], qb[..., 1], qb[..., 2], qb[..., 3]
    out = np.empty_like(qb)
    out[..., 0] = aw * bw - ax * bx - ay * by - az * bz
    out[..., 1] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 2] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 3] = aw * bz + ax * by - ay * bx + az * bw
    return out


def _cross_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """手写叉积，避免 np.cross 在小数组上的 moveaxis 开销。"""
    out = np.empty_like(a)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def quat_apply_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """批量旋转向量，q 可为 (4,) 或 (B,4)，v 为 (B,3)。"""
    q = np.broadcast_to(q, v.shape[:-1] + (4,))
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * _cross_batch(qv, v)
    return v + qw * t + _cross_batch(qv, t)


def quat_unique(q: np.ndarray) -> np.ndarray:
    return q * np.sign(q[3]) if q[3] < 0 else q


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def quat_inv(q: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_negQuat(out, q)
    return out


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.empty(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty(3)
    mujoco.mju_rotVecQuat(out, v, q)
    return out


def gravity_from_quat(q: np.ndarray) -> np.ndarray:
    """R^T @ (0,0,-1)，等价于用共轭四元数旋转重力向量。"""
    out = np.empty(3)
    qc = np.empty(4)
    mujoco.mju_negQuat(qc, q)
    mujoco.mju_rotVecQuat(out, GRAVITY_W, qc)
    return out


def quat_error_magnitude(q1: np.ndarray, q2: np.ndarray) -> float:
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def yaw_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_unique(q)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
