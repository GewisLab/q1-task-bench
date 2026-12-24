"""Triton Ascend explicit position-integration kernel."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cann import libdevice

    from .common import HAS_TRITON, quat_mul_tl
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _explicit_integrate_kernel(
        qpos_ptr,
        qvel_ptr,
        out_ptr,
        dt,
    ):
        env = tl.program_id(0)
        base = env * 29
        x = tl.load(qpos_ptr + base) + tl.load(qvel_ptr + env * 28) * dt
        y = tl.load(qpos_ptr + base + 1) + tl.load(qvel_ptr + env * 28 + 1) * dt
        z = tl.load(qpos_ptr + base + 2) + tl.load(qvel_ptr + env * 28 + 2) * dt
        qw = tl.load(qpos_ptr + base + 3)
        qx = tl.load(qpos_ptr + base + 4)
        qy = tl.load(qpos_ptr + base + 5)
        qz = tl.load(qpos_ptr + base + 6)
        wx = tl.load(qvel_ptr + env * 28 + 3)
        wy = tl.load(qvel_ptr + env * 28 + 4)
        wz = tl.load(qvel_ptr + env * 28 + 5)
        speed = tl.sqrt(wx * wx + wy * wy + wz * wz)
        small = speed <= 1e-8
        safe_speed = tl.where(small, 1.0, speed)
        scale = tl.where(
            small,
            0.5 * dt,
            libdevice.sin(speed * dt * 0.5) / safe_speed,
        )
        angle = speed * dt * 0.5
        dw = libdevice.cos(angle)
        dx, dy, dz = wx * scale, wy * scale, wz * scale
        qw, qx, qy, qz = quat_mul_tl(qw, qx, qy, qz, dw, dx, dy, dz)
        norm = tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        tl.store(out_ptr + base, x)
        tl.store(out_ptr + base + 1, y)
        tl.store(out_ptr + base + 2, z)
        tl.store(out_ptr + base + 3, qw / norm)
        tl.store(out_ptr + base + 4, qx / norm)
        tl.store(out_ptr + base + 5, qy / norm)
        tl.store(out_ptr + base + 6, qz / norm)
        for joint in tl.static_range(22):
            index = 7 + joint
            tl.store(
                out_ptr + base + index,
                tl.load(qpos_ptr + base + index)
                + tl.load(qvel_ptr + env * 28 + 6 + joint) * dt,
            )
