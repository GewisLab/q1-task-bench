"""Shared Triton Ascend math helpers for Q1 physics kernels."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl  # noqa: F401

    HAS_TRITON = True
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def quat_mul_tl(aw, ax, ay, az, bw, bx, by, bz):
        return (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    @triton.jit
    def quat_apply_tl(qw, qx, qy, qz, vx, vy, vz):
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        return (
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        )
