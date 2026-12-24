"""Fused Triton Ascend world-frame Jacobian kernel for Q1."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl

    from .common import HAS_TRITON, quat_apply_tl
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _cross_tl(ax, ay, az, bx, by, bz):
        return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx

    @triton.jit
    def _jacobian_kernel(
        poses_ptr,
        joint_anchor_ptr,
        joint_axis_ptr,
        jacp_ptr,
        jacr_ptr,
        PARENTS: tl.constexpr,
        JOINT_TYPES: tl.constexpr,
        DOF_ADDRESSES: tl.constexpr,
        IS_ANCESTOR: tl.constexpr,
        NUM_BODIES: tl.constexpr,
    ):
        env = tl.program_id(0)
        root_pose = env * NUM_BODIES * 7
        root_x = tl.load(poses_ptr + root_pose)
        root_y = tl.load(poses_ptr + root_pose + 1)
        root_z = tl.load(poses_ptr + root_pose + 2)
        qw = tl.load(poses_ptr + root_pose + 3)
        qx = tl.load(poses_ptr + root_pose + 4)
        qy = tl.load(poses_ptr + root_pose + 5)
        qz = tl.load(poses_ptr + root_pose + 6)
        axis0_x, axis0_y, axis0_z = quat_apply_tl(qw, qx, qy, qz, 1.0, 0.0, 0.0)
        axis1_x, axis1_y, axis1_z = quat_apply_tl(qw, qx, qy, qz, 0.0, 1.0, 0.0)
        axis2_x, axis2_y, axis2_z = quat_apply_tl(qw, qx, qy, qz, 0.0, 0.0, 1.0)

        for body in tl.static_range(NUM_BODIES):
            pose_base = (env * NUM_BODIES + body) * 7
            state_base = (env * NUM_BODIES + body) * 3 * 28
            x = tl.load(poses_ptr + pose_base)
            y = tl.load(poses_ptr + pose_base + 1)
            z = tl.load(poses_ptr + pose_base + 2)
            rx, ry, rz = x - root_x, y - root_y, z - root_z

            tl.store(jacp_ptr + state_base + 0, 1.0)
            tl.store(jacp_ptr + state_base + 29, 1.0)
            tl.store(jacp_ptr + state_base + 2 * 29, 1.0)

            cx, cy, cz = _cross_tl(axis0_x, axis0_y, axis0_z, rx, ry, rz)
            tl.store(jacp_ptr + state_base + 3, cx)
            tl.store(jacp_ptr + state_base + 28 + 3, cy)
            tl.store(jacp_ptr + state_base + 2 * 28 + 3, cz)
            cx, cy, cz = _cross_tl(axis1_x, axis1_y, axis1_z, rx, ry, rz)
            tl.store(jacp_ptr + state_base + 4, cx)
            tl.store(jacp_ptr + state_base + 28 + 4, cy)
            tl.store(jacp_ptr + state_base + 2 * 28 + 4, cz)
            cx, cy, cz = _cross_tl(axis2_x, axis2_y, axis2_z, rx, ry, rz)
            tl.store(jacp_ptr + state_base + 5, cx)
            tl.store(jacp_ptr + state_base + 28 + 5, cy)
            tl.store(jacp_ptr + state_base + 2 * 28 + 5, cz)

            for ancestor in tl.static_range(NUM_BODIES):
                if IS_ANCESTOR[body][ancestor]:
                    ancestor_pose = (env * NUM_BODIES + ancestor) * 7
                    aqw = tl.load(poses_ptr + ancestor_pose + 3)
                    aqx = tl.load(poses_ptr + ancestor_pose + 4)
                    aqy = tl.load(poses_ptr + ancestor_pose + 5)
                    aqz = tl.load(poses_ptr + ancestor_pose + 6)
                    axis_x = tl.load(joint_axis_ptr + ancestor * 3)
                    axis_y = tl.load(joint_axis_ptr + ancestor * 3 + 1)
                    axis_z = tl.load(joint_axis_ptr + ancestor * 3 + 2)
                    axis_x, axis_y, axis_z = quat_apply_tl(
                        aqw, aqx, aqy, aqz, axis_x, axis_y, axis_z
                    )
                    dof = DOF_ADDRESSES[ancestor]
                    if JOINT_TYPES[ancestor] == 2:
                        anchor_x = tl.load(joint_anchor_ptr + ancestor * 3)
                        anchor_y = tl.load(joint_anchor_ptr + ancestor * 3 + 1)
                        anchor_z = tl.load(joint_anchor_ptr + ancestor * 3 + 2)
                        anchor_x, anchor_y, anchor_z = quat_apply_tl(
                            aqw, aqx, aqy, aqz, anchor_x, anchor_y, anchor_z
                        )
                        joint_x = tl.load(poses_ptr + ancestor_pose) + anchor_x
                        joint_y = tl.load(poses_ptr + ancestor_pose + 1) + anchor_y
                        joint_z = tl.load(poses_ptr + ancestor_pose + 2) + anchor_z
                        cx, cy, cz = _cross_tl(
                            axis_x, axis_y, axis_z, x - joint_x, y - joint_y, z - joint_z
                        )
                        tl.store(jacp_ptr + state_base + dof, cx)
                        tl.store(jacp_ptr + state_base + 28 + dof, cy)
                        tl.store(jacp_ptr + state_base + 2 * 28 + dof, cz)
                        tl.store(jacr_ptr + state_base + dof, axis_x)
                        tl.store(jacr_ptr + state_base + 28 + dof, axis_y)
                        tl.store(jacr_ptr + state_base + 2 * 28 + dof, axis_z)
                    elif JOINT_TYPES[ancestor] == 3:
                        tl.store(jacp_ptr + state_base + dof, axis_x)
                        tl.store(jacp_ptr + state_base + 28 + dof, axis_y)
                        tl.store(jacp_ptr + state_base + 2 * 28 + dof, axis_z)
