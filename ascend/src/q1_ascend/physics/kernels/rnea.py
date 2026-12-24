"""Fused Triton Ascend Newton-Euler recursion for Q1."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    from .common import HAS_TRITON, quat_apply_tl, quat_mul_tl
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _cross_tl(ax, ay, az, bx, by, bz):
        return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx

    @triton.jit
    def _inertia_mul_tl(qw, qx, qy, qz, iqw, iqx, iqy, iqz, inertia_x, inertia_y, inertia_z, vx, vy, vz):
        bx, by, bz = quat_apply_tl(qw, -qx, -qy, -qz, vx, vy, vz)
        ix, iy, iz = quat_apply_tl(iqw, -iqx, -iqy, -iqz, bx, by, bz)
        ix, iy, iz = ix * inertia_x, iy * inertia_y, iz * inertia_z
        bx, by, bz = quat_apply_tl(iqw, iqx, iqy, iqz, ix, iy, iz)
        return quat_apply_tl(qw, qx, qy, qz, bx, by, bz)

    @triton.jit
    def _rnea_kernel(
        qpos_ptr,
        qvel_ptr,
        qacc_ptr,
        body_pos_ptr,
        body_quat_ptr,
        joint_anchor_ptr,
        joint_axis_ptr,
        body_mass_ptr,
        body_inertia_ptr,
        body_ipos_ptr,
        body_iquat_ptr,
        poses_ptr,
        omega_ptr,
        velocity_ptr,
        alpha_ptr,
        acceleration_ptr,
        force_ptr,
        moment_ptr,
        out_ptr,
        gravity,
        PARENTS: tl.constexpr,
        JOINT_TYPES: tl.constexpr,
        QPOS_ADDRESSES: tl.constexpr,
        DOF_ADDRESSES: tl.constexpr,
        NUM_BODIES: tl.constexpr,
    ):
        env = tl.program_id(0)
        qpos_base = env * 29
        qvel_base = env * 28
        qacc_base = env * 28

        for body in tl.static_range(NUM_BODIES):
            parent = PARENTS[body]
            bx = tl.load(body_pos_ptr + body * 3)
            by = tl.load(body_pos_ptr + body * 3 + 1)
            bz = tl.load(body_pos_ptr + body * 3 + 2)
            if parent < 0:
                px, py, pz = 0.0, 0.0, 0.0
                pqw, pqx, pqy, pqz = 1.0, 0.0, 0.0, 0.0
            else:
                parent_base = (env * NUM_BODIES + parent) * 7
                px = tl.load(poses_ptr + parent_base)
                py = tl.load(poses_ptr + parent_base + 1)
                pz = tl.load(poses_ptr + parent_base + 2)
                pqw = tl.load(poses_ptr + parent_base + 3)
                pqx = tl.load(poses_ptr + parent_base + 4)
                pqy = tl.load(poses_ptr + parent_base + 5)
                pqz = tl.load(poses_ptr + parent_base + 6)
            rx, ry, rz = quat_apply_tl(pqw, pqx, pqy, pqz, bx, by, bz)
            x, y, z = px + rx, py + ry, pz + rz
            bqw = tl.load(body_quat_ptr + body * 4)
            bqx = tl.load(body_quat_ptr + body * 4 + 1)
            bqy = tl.load(body_quat_ptr + body * 4 + 2)
            bqz = tl.load(body_quat_ptr + body * 4 + 3)
            qw, qx, qy, qz = quat_mul_tl(pqw, pqx, pqy, pqz, bqw, bqx, bqy, bqz)
            norm = tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm

            joint_type = JOINT_TYPES[body]
            address = QPOS_ADDRESSES[body]
            if joint_type == 1:
                x = tl.load(qpos_ptr + qpos_base + address)
                y = tl.load(qpos_ptr + qpos_base + address + 1)
                z = tl.load(qpos_ptr + qpos_base + address + 2)
                qw = tl.load(qpos_ptr + qpos_base + address + 3)
                qx = tl.load(qpos_ptr + qpos_base + address + 4)
                qy = tl.load(qpos_ptr + qpos_base + address + 5)
                qz = tl.load(qpos_ptr + qpos_base + address + 6)
                norm = tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
            elif joint_type == 2:
                ax = tl.load(joint_anchor_ptr + body * 3)
                ay = tl.load(joint_anchor_ptr + body * 3 + 1)
                az = tl.load(joint_anchor_ptr + body * 3 + 2)
                rx, ry, rz = quat_apply_tl(qw, qx, qy, qz, ax, ay, az)
                x, y, z = x + rx, y + ry, z + rz
                angle = tl.load(qpos_ptr + qpos_base + address)
                half = angle * 0.5
                jqw = tl.cos(half)
                jqs = tl.sin(half)
                jqx = tl.load(joint_axis_ptr + body * 3) * jqs
                jqy = tl.load(joint_axis_ptr + body * 3 + 1) * jqs
                jqz = tl.load(joint_axis_ptr + body * 3 + 2) * jqs
                qw, qx, qy, qz = quat_mul_tl(qw, qx, qy, qz, jqw, jqx, jqy, jqz)
                norm = tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
            elif joint_type == 3:
                axis_x = tl.load(joint_axis_ptr + body * 3)
                axis_y = tl.load(joint_axis_ptr + body * 3 + 1)
                axis_z = tl.load(joint_axis_ptr + body * 3 + 2)
                distance = tl.load(qpos_ptr + qpos_base + address)
                rx, ry, rz = quat_apply_tl(
                    qw, qx, qy, qz, axis_x * distance, axis_y * distance, axis_z * distance
                )
                x, y, z = x + rx, y + ry, z + rz

            pose_base = (env * NUM_BODIES + body) * 7
            tl.store(poses_ptr + pose_base, x)
            tl.store(poses_ptr + pose_base + 1, y)
            tl.store(poses_ptr + pose_base + 2, z)
            tl.store(poses_ptr + pose_base + 3, qw)
            tl.store(poses_ptr + pose_base + 4, qx)
            tl.store(poses_ptr + pose_base + 5, qy)
            tl.store(poses_ptr + pose_base + 6, qz)

            if parent < 0:
                wx, wy, wz = quat_apply_tl(
                    qw, qx, qy, qz,
                    tl.load(qvel_ptr + qvel_base + 3),
                    tl.load(qvel_ptr + qvel_base + 4),
                    tl.load(qvel_ptr + qvel_base + 5),
                )
                vx, vy, vz = (
                    tl.load(qvel_ptr + qvel_base),
                    tl.load(qvel_ptr + qvel_base + 1),
                    tl.load(qvel_ptr + qvel_base + 2),
                )
                alx, aly, alz = quat_apply_tl(
                    qw, qx, qy, qz,
                    tl.load(qacc_ptr + qacc_base + 3),
                    tl.load(qacc_ptr + qacc_base + 4),
                    tl.load(qacc_ptr + qacc_base + 5),
                )
                acx, acy, acz = (
                    tl.load(qacc_ptr + qacc_base),
                    tl.load(qacc_ptr + qacc_base + 1),
                    tl.load(qacc_ptr + qacc_base + 2),
                )
            else:
                parent_state = env * NUM_BODIES * 3 + parent * 3
                pw_x = tl.load(omega_ptr + parent_state)
                pw_y = tl.load(omega_ptr + parent_state + 1)
                pw_z = tl.load(omega_ptr + parent_state + 2)
                pv_x = tl.load(velocity_ptr + parent_state)
                pv_y = tl.load(velocity_ptr + parent_state + 1)
                pv_z = tl.load(velocity_ptr + parent_state + 2)
                pa_x = tl.load(alpha_ptr + parent_state)
                pa_y = tl.load(alpha_ptr + parent_state + 1)
                pa_z = tl.load(alpha_ptr + parent_state + 2)
                pac_x = tl.load(acceleration_ptr + parent_state)
                pac_y = tl.load(acceleration_ptr + parent_state + 1)
                pac_z = tl.load(acceleration_ptr + parent_state + 2)
                rx, ry, rz = x - px, y - py, z - pz
                if joint_type == 0:
                    wx, wy, wz = pw_x, pw_y, pw_z
                    cx, cy, cz = _cross_tl(pw_x, pw_y, pw_z, rx, ry, rz)
                    vx, vy, vz = pv_x + cx, pv_y + cy, pv_z + cz
                    alx, aly, alz = pa_x, pa_y, pa_z
                    cx, cy, cz = _cross_tl(pa_x, pa_y, pa_z, rx, ry, rz)
                    dx, dy, dz = _cross_tl(pw_x, pw_y, pw_z, rx, ry, rz)
                    ex, ey, ez = _cross_tl(pw_x, pw_y, pw_z, dx, dy, dz)
                    acx, acy, acz = pac_x + cx + ex, pac_y + cy + ey, pac_z + cz + ez
                else:
                    axis_x = tl.load(joint_axis_ptr + body * 3)
                    axis_y = tl.load(joint_axis_ptr + body * 3 + 1)
                    axis_z = tl.load(joint_axis_ptr + body * 3 + 2)
                    axis_x, axis_y, axis_z = quat_apply_tl(
                        qw, qx, qy, qz, axis_x, axis_y, axis_z
                    )
                    dof = DOF_ADDRESSES[body]
                    qd = tl.load(qvel_ptr + qvel_base + dof)
                    qdd = tl.load(qacc_ptr + qacc_base + dof)
                    if joint_type == 2:
                        anchor_x = tl.load(joint_anchor_ptr + body * 3)
                        anchor_y = tl.load(joint_anchor_ptr + body * 3 + 1)
                        anchor_z = tl.load(joint_anchor_ptr + body * 3 + 2)
                        anchor_x, anchor_y, anchor_z = quat_apply_tl(
                            qw, qx, qy, qz, anchor_x, anchor_y, anchor_z
                        )
                        jrx, jry, jrz = rx + anchor_x, ry + anchor_y, rz + anchor_z
                        lx, ly, lz = -anchor_x, -anchor_y, -anchor_z
                        jwx, jwy, jwz = axis_x * qd, axis_y * qd, axis_z * qd
                        jax, jay, jaz = axis_x * qdd, axis_y * qdd, axis_z * qdd
                        wx, wy, wz = pw_x + jwx, pw_y + jwy, pw_z + jwz
                        cx, cy, cz = _cross_tl(pw_x, pw_y, pw_z, jrx, jry, jrz)
                        dx, dy, dz = _cross_tl(jwx, jwy, jwz, lx, ly, lz)
                        vx, vy, vz = pv_x + cx + dx, pv_y + cy + dy, pv_z + cz + dz
                        cx, cy, cz = _cross_tl(pw_x, pw_y, pw_z, jwx, jwy, jwz)
                        alx, aly, alz = pa_x + jax + cx, pa_y + jay + cy, pa_z + jaz + cz
                        cx, cy, cz = _cross_tl(pa_x, pa_y, pa_z, jrx, jry, jrz)
                        dx, dy, dz = _cross_tl(pw_x, pw_y, pw_z, jrx, jry, jrz)
                        ex, ey, ez = _cross_tl(pw_x, pw_y, pw_z, dx, dy, dz)
                        fx, fy, fz = _cross_tl(jax, jay, jaz, lx, ly, lz)
                        gx, gy, gz = _cross_tl(jwx, jwy, jwz, lx, ly, lz)
                        hx, hy, hz = _cross_tl(jwx, jwy, jwz, gx, gy, gz)
                        ix, iy, iz = _cross_tl(pw_x, pw_y, pw_z, gx, gy, gz)
                        acx = pac_x + cx + ex + fx + hx + 2.0 * ix
                        acy = pac_y + cy + ey + fy + hy + 2.0 * iy
                        acz = pac_z + cz + ez + fz + hz + 2.0 * iz
                    else:
                        wx, wy, wz = pw_x, pw_y, pw_z
                        cx, cy, cz = _cross_tl(pw_x, pw_y, pw_z, rx, ry, rz)
                        vx, vy, vz = pv_x + cx + axis_x * qd, pv_y + cy + axis_y * qd, pv_z + cz + axis_z * qd
                        alx, aly, alz = pa_x, pa_y, pa_z
                        cx, cy, cz = _cross_tl(pa_x, pa_y, pa_z, rx, ry, rz)
                        dx, dy, dz = _cross_tl(pw_x, pw_y, pw_z, rx, ry, rz)
                        ex, ey, ez = _cross_tl(pw_x, pw_y, pw_z, dx, dy, dz)
                        fx, fy, fz = _cross_tl(pw_x, pw_y, pw_z, axis_x * qd, axis_y * qd, axis_z * qd)
                        acx = pac_x + cx + ex + axis_x * qdd + 2.0 * fx
                        acy = pac_y + cy + ey + axis_y * qdd + 2.0 * fy
                        acz = pac_z + cz + ez + axis_z * qdd + 2.0 * fz

            state_base = env * NUM_BODIES * 3 + body * 3
            tl.store(omega_ptr + state_base, wx)
            tl.store(omega_ptr + state_base + 1, wy)
            tl.store(omega_ptr + state_base + 2, wz)
            tl.store(velocity_ptr + state_base, vx)
            tl.store(velocity_ptr + state_base + 1, vy)
            tl.store(velocity_ptr + state_base + 2, vz)
            tl.store(alpha_ptr + state_base, alx)
            tl.store(alpha_ptr + state_base + 1, aly)
            tl.store(alpha_ptr + state_base + 2, alz)
            tl.store(acceleration_ptr + state_base, acx)
            tl.store(acceleration_ptr + state_base + 1, acy)
            tl.store(acceleration_ptr + state_base + 2, acz)

        for body in tl.static_range(NUM_BODIES):
            pose_base = (env * NUM_BODIES + body) * 7
            state_base = env * NUM_BODIES * 3 + body * 3
            qw = tl.load(poses_ptr + pose_base + 3)
            qx = tl.load(poses_ptr + pose_base + 4)
            qy = tl.load(poses_ptr + pose_base + 5)
            qz = tl.load(poses_ptr + pose_base + 6)
            wx = tl.load(omega_ptr + state_base)
            wy = tl.load(omega_ptr + state_base + 1)
            wz = tl.load(omega_ptr + state_base + 2)
            alx = tl.load(alpha_ptr + state_base)
            aly = tl.load(alpha_ptr + state_base + 1)
            alz = tl.load(alpha_ptr + state_base + 2)
            acx = tl.load(acceleration_ptr + state_base)
            acy = tl.load(acceleration_ptr + state_base + 1)
            acz = tl.load(acceleration_ptr + state_base + 2)
            ipx = tl.load(body_ipos_ptr + body * 3)
            ipy = tl.load(body_ipos_ptr + body * 3 + 1)
            ipz = tl.load(body_ipos_ptr + body * 3 + 2)
            cx, cy, cz = quat_apply_tl(qw, qx, qy, qz, ipx, ipy, ipz)
            tx, ty, tz = _cross_tl(alx, aly, alz, cx, cy, cz)
            ux, uy, uz = _cross_tl(wx, wy, wz, cx, cy, cz)
            vx, vy, vz = _cross_tl(wx, wy, wz, ux, uy, uz)
            mass = tl.load(body_mass_ptr + body)
            fx, fy, fz = mass * (acx + tx + vx), mass * (acy + ty + vy), mass * (acz + tz + vz + gravity)
            iqw = tl.load(body_iquat_ptr + body * 4)
            iqx = tl.load(body_iquat_ptr + body * 4 + 1)
            iqy = tl.load(body_iquat_ptr + body * 4 + 2)
            iqz = tl.load(body_iquat_ptr + body * 4 + 3)
            inertia_x = tl.load(body_inertia_ptr + body * 3)
            inertia_y = tl.load(body_inertia_ptr + body * 3 + 1)
            inertia_z = tl.load(body_inertia_ptr + body * 3 + 2)
            ax, ay, az = _inertia_mul_tl(qw, qx, qy, qz, iqw, iqx, iqy, iqz, inertia_x, inertia_y, inertia_z, alx, aly, alz)
            bx, by, bz = _inertia_mul_tl(qw, qx, qy, qz, iqw, iqx, iqy, iqz, inertia_x, inertia_y, inertia_z, wx, wy, wz)
            dx, dy, dz = _cross_tl(wx, wy, wz, bx, by, bz)
            ex, ey, ez = _cross_tl(cx, cy, cz, fx, fy, fz)
            mx, my, mz = ax + dx + ex, ay + dy + ey, az + dz + ez
            tl.store(force_ptr + state_base, fx)
            tl.store(force_ptr + state_base + 1, fy)
            tl.store(force_ptr + state_base + 2, fz)
            tl.store(moment_ptr + state_base, mx)
            tl.store(moment_ptr + state_base + 1, my)
            tl.store(moment_ptr + state_base + 2, mz)

        for body in tl.static_range(NUM_BODIES - 1, -1, -1):
            parent = PARENTS[body]
            pose_base = (env * NUM_BODIES + body) * 7
            state_base = env * NUM_BODIES * 3 + body * 3
            fx = tl.load(force_ptr + state_base)
            fy = tl.load(force_ptr + state_base + 1)
            fz = tl.load(force_ptr + state_base + 2)
            mx = tl.load(moment_ptr + state_base)
            my = tl.load(moment_ptr + state_base + 1)
            mz = tl.load(moment_ptr + state_base + 2)
            if parent < 0:
                out_base = env * 28
                tl.store(out_ptr + out_base, tl.load(out_ptr + out_base) + fx)
                tl.store(out_ptr + out_base + 1, tl.load(out_ptr + out_base + 1) + fy)
                tl.store(out_ptr + out_base + 2, tl.load(out_ptr + out_base + 2) + fz)
                qw = tl.load(poses_ptr + pose_base + 3)
                qx = tl.load(poses_ptr + pose_base + 4)
                qy = tl.load(poses_ptr + pose_base + 5)
                qz = tl.load(poses_ptr + pose_base + 6)
                nx, ny, nz = quat_apply_tl(qw, -qx, -qy, -qz, mx, my, mz)
                tl.store(out_ptr + out_base + 3, tl.load(out_ptr + out_base + 3) + nx)
                tl.store(out_ptr + out_base + 4, tl.load(out_ptr + out_base + 4) + ny)
                tl.store(out_ptr + out_base + 5, tl.load(out_ptr + out_base + 5) + nz)
            else:
                joint_type = JOINT_TYPES[body]
                dof = DOF_ADDRESSES[body]
                if joint_type == 2:
                    qw = tl.load(poses_ptr + pose_base + 3)
                    qx = tl.load(poses_ptr + pose_base + 4)
                    qy = tl.load(poses_ptr + pose_base + 5)
                    qz = tl.load(poses_ptr + pose_base + 6)
                    anchor_x = tl.load(joint_anchor_ptr + body * 3)
                    anchor_y = tl.load(joint_anchor_ptr + body * 3 + 1)
                    anchor_z = tl.load(joint_anchor_ptr + body * 3 + 2)
                    anchor_x, anchor_y, anchor_z = quat_apply_tl(qw, qx, qy, qz, anchor_x, anchor_y, anchor_z)
                    axis_x = tl.load(joint_axis_ptr + body * 3)
                    axis_y = tl.load(joint_axis_ptr + body * 3 + 1)
                    axis_z = tl.load(joint_axis_ptr + body * 3 + 2)
                    axis_x, axis_y, axis_z = quat_apply_tl(qw, qx, qy, qz, axis_x, axis_y, axis_z)
                    tx, ty, tz = _cross_tl(anchor_x, anchor_y, anchor_z, fx, fy, fz)
                    torque = axis_x * (mx + tx) + axis_y * (my + ty) + axis_z * (mz + tz)
                    out_index = env * 28 + dof
                    tl.store(out_ptr + out_index, tl.load(out_ptr + out_index) + torque)
                elif joint_type == 3:
                    qw = tl.load(poses_ptr + pose_base + 3)
                    qx = tl.load(poses_ptr + pose_base + 4)
                    qy = tl.load(poses_ptr + pose_base + 5)
                    qz = tl.load(poses_ptr + pose_base + 6)
                    axis_x = tl.load(joint_axis_ptr + body * 3)
                    axis_y = tl.load(joint_axis_ptr + body * 3 + 1)
                    axis_z = tl.load(joint_axis_ptr + body * 3 + 2)
                    axis_x, axis_y, axis_z = quat_apply_tl(qw, qx, qy, qz, axis_x, axis_y, axis_z)
                    out_index = env * 28 + dof
                    tl.store(out_ptr + out_index, tl.load(out_ptr + out_index) + axis_x * fx + axis_y * fy + axis_z * fz)
                parent_pose = (env * NUM_BODIES + parent) * 7
                parent_state = env * NUM_BODIES * 3 + parent * 3
                rx = tl.load(poses_ptr + pose_base) - tl.load(poses_ptr + parent_pose)
                ry = tl.load(poses_ptr + pose_base + 1) - tl.load(poses_ptr + parent_pose + 1)
                rz = tl.load(poses_ptr + pose_base + 2) - tl.load(poses_ptr + parent_pose + 2)
                tx, ty, tz = _cross_tl(rx, ry, rz, fx, fy, fz)
                tl.store(force_ptr + parent_state, tl.load(force_ptr + parent_state) + fx)
                tl.store(force_ptr + parent_state + 1, tl.load(force_ptr + parent_state + 1) + fy)
                tl.store(force_ptr + parent_state + 2, tl.load(force_ptr + parent_state + 2) + fz)
                tl.store(moment_ptr + parent_state, tl.load(moment_ptr + parent_state) + mx + tx)
                tl.store(moment_ptr + parent_state + 1, tl.load(moment_ptr + parent_state + 1) + my + ty)
                tl.store(moment_ptr + parent_state + 2, tl.load(moment_ptr + parent_state + 2) + mz + tz)
