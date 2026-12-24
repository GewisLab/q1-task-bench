"""Triton Ascend batched forward-kinematics kernel."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    from .common import HAS_TRITON, quat_apply_tl, quat_mul_tl
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _batched_fk_kernel(
        qpos_ptr,
        body_pos_ptr,
        body_quat_ptr,
        joint_anchor_ptr,
        joint_axis_ptr,
        out_ptr,
        PARENTS: tl.constexpr,
        JOINT_TYPES: tl.constexpr,
        QPOS_ADDRESSES: tl.constexpr,
        NUM_BODIES: tl.constexpr,
    ):
        env = tl.program_id(0)
        for body in tl.static_range(NUM_BODIES):
            parent = PARENTS[body]
            if parent < 0:
                px, py, pz = 0.0, 0.0, 0.0
                pqw, pqx, pqy, pqz = 1.0, 0.0, 0.0, 0.0
            else:
                parent_base = (env * NUM_BODIES + parent) * 7
                px = tl.load(out_ptr + parent_base)
                py = tl.load(out_ptr + parent_base + 1)
                pz = tl.load(out_ptr + parent_base + 2)
                pqw = tl.load(out_ptr + parent_base + 3)
                pqx = tl.load(out_ptr + parent_base + 4)
                pqy = tl.load(out_ptr + parent_base + 5)
                pqz = tl.load(out_ptr + parent_base + 6)

            bx = tl.load(body_pos_ptr + body * 3)
            by = tl.load(body_pos_ptr + body * 3 + 1)
            bz = tl.load(body_pos_ptr + body * 3 + 2)
            rx, ry, rz = quat_apply_tl(pqw, pqx, pqy, pqz, bx, by, bz)
            x, y, z = px + rx, py + ry, pz + rz
            bqw = tl.load(body_quat_ptr + body * 4)
            bqx = tl.load(body_quat_ptr + body * 4 + 1)
            bqy = tl.load(body_quat_ptr + body * 4 + 2)
            bqz = tl.load(body_quat_ptr + body * 4 + 3)
            qw, qx, qy, qz = quat_mul_tl(
                pqw, pqx, pqy, pqz, bqw, bqx, bqy, bqz
            )
            norm = tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm

            joint_type = JOINT_TYPES[body]
            address = QPOS_ADDRESSES[body]
            if joint_type == 1:
                x = tl.load(qpos_ptr + env * 29 + address)
                y = tl.load(qpos_ptr + env * 29 + address + 1)
                z = tl.load(qpos_ptr + env * 29 + address + 2)
                qw = tl.load(qpos_ptr + env * 29 + address + 3)
                qx = tl.load(qpos_ptr + env * 29 + address + 4)
                qy = tl.load(qpos_ptr + env * 29 + address + 5)
                qz = tl.load(qpos_ptr + env * 29 + address + 6)
                norm = tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
            elif joint_type == 2:
                ax = tl.load(joint_anchor_ptr + body * 3)
                ay = tl.load(joint_anchor_ptr + body * 3 + 1)
                az = tl.load(joint_anchor_ptr + body * 3 + 2)
                rx, ry, rz = quat_apply_tl(qw, qx, qy, qz, ax, ay, az)
                x, y, z = x + rx, y + ry, z + rz
                angle = tl.load(qpos_ptr + env * 29 + address)
                half = angle * 0.5
                jqw = tl.cos(half)
                jqs = tl.sin(half)
                jqx = tl.load(joint_axis_ptr + body * 3) * jqs
                jqy = tl.load(joint_axis_ptr + body * 3 + 1) * jqs
                jqz = tl.load(joint_axis_ptr + body * 3 + 2) * jqs
                qw, qx, qy, qz = quat_mul_tl(
                    qw, qx, qy, qz, jqw, jqx, jqy, jqz
                )
                norm = tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
            elif joint_type == 3:
                axis_x = tl.load(joint_axis_ptr + body * 3)
                axis_y = tl.load(joint_axis_ptr + body * 3 + 1)
                axis_z = tl.load(joint_axis_ptr + body * 3 + 2)
                distance = tl.load(qpos_ptr + env * 29 + address)
                rx, ry, rz = quat_apply_tl(
                    qw,
                    qx,
                    qy,
                    qz,
                    axis_x * distance,
                    axis_y * distance,
                    axis_z * distance,
                )
                x, y, z = x + rx, y + ry, z + rz

            base = (env * NUM_BODIES + body) * 7
            tl.store(out_ptr + base, x)
            tl.store(out_ptr + base + 1, y)
            tl.store(out_ptr + base + 2, z)
            tl.store(out_ptr + base + 3, qw)
            tl.store(out_ptr + base + 4, qx)
            tl.store(out_ptr + base + 5, qy)
            tl.store(out_ptr + base + 6, qz)
