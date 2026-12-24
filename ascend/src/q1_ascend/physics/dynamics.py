"""Batched rigid-body dynamics operators executed through torch_npu/CANN.

The implementations use FP32 SoA tensors on NPU and are validated against
MuJoCo 3.7 FP64 reference APIs. They do not replace contact or constraint solve.
"""

from __future__ import annotations

import torch

from .operators import batched_fk_npu
from .topology import (
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_HINGE,
    JOINT_SLIDE,
    Q1_NV,
    Q1Topology,
)


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        dim=-1,
    )


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * _cross(qv, v)
    return v + qw * t + _cross(qv, t)


def _quat_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _validate(qpos: torch.Tensor, qvel: torch.Tensor, topology: Q1Topology) -> int:
    if not qpos.is_npu or not qvel.is_npu:
        raise ValueError("qpos/qvel 必须为 NPU tensor")
    if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
        raise ValueError("qpos/qvel 必须为 float32")
    if qpos.ndim != 2 or qpos.shape[1] != 29 or qvel.shape != (qpos.shape[0], Q1_NV):
        raise ValueError("qpos/qvel 形状不符合 Q1 契约")
    if topology.num_bodies != 26:
        raise ValueError("当前动力学算子仅支持 Q1 26 body 拓扑")
    return qpos.shape[0]


def _world_inertia(
    quat: torch.Tensor,
    topology: Q1Topology,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    body_iquat = torch.as_tensor(topology.body_iquat, dtype=quat.dtype, device=device)
    inertia = torch.as_tensor(topology.body_inertia, dtype=quat.dtype, device=device)
    mass = torch.as_tensor(topology.body_mass, dtype=quat.dtype, device=device)
    ipos = torch.as_tensor(topology.body_ipos, dtype=quat.dtype, device=device)
    rotation = _quat_matrix(quat) @ _quat_matrix(body_iquat)[None]
    diagonal = torch.diag_embed(inertia)[None]
    inertia_world = rotation @ diagonal @ rotation.transpose(-1, -2)
    com_offset = _quat_rotate(quat, ipos[None])
    return inertia_world, com_offset, mass[None]


def _rnea_impl(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    qacc: torch.Tensor,
    topology: Q1Topology,
) -> torch.Tensor:
    """RNEA for qacc [N,nv,B], returning [N,nv,B]."""
    nenv = _validate(qpos, qvel, topology)
    if qacc.shape[:2] != (nenv, Q1_NV) or qacc.ndim != 3:
        raise ValueError("qacc 必须为 (N,nv,B)")
    basis = qacc.shape[2]
    poses = batched_fk_npu(qpos, topology)
    pos = poses[..., :3]
    quat = poses[..., 3:7]
    inertia_world, com_offset, mass = _world_inertia(quat, topology, qpos.device)
    qvel_e = qvel[:, None, :].expand(nenv, basis, Q1_NV)
    qacc_e = qacc

    omega: list[torch.Tensor | None] = [None] * topology.num_bodies
    velocity: list[torch.Tensor | None] = [None] * topology.num_bodies
    alpha: list[torch.Tensor | None] = [None] * topology.num_bodies
    acceleration: list[torch.Tensor | None] = [None] * topology.num_bodies

    for i in range(topology.num_bodies):
        parent = topology.parents[i]
        if parent < 0:
            root_rotation = _quat_matrix(quat[:, 0])
            omega[i] = torch.matmul(
                root_rotation[:, None, :, :],
                qvel_e[..., 3:6].unsqueeze(-1),
            ).squeeze(-1)
            velocity[i] = qvel_e[..., 0:3]
            alpha[i] = torch.matmul(
                root_rotation[:, None, :, :],
                qacc_e[:, 3:6, :].transpose(1, 2).unsqueeze(-1),
            ).squeeze(-1)
            acceleration[i] = qacc_e[:, 0:3, :].transpose(1, 2)
            continue
        r = (pos[:, i] - pos[:, parent])[:, None, :].expand(nenv, basis, 3)
        parent_omega = omega[parent]
        parent_velocity = velocity[parent]
        parent_alpha = alpha[parent]
        parent_acceleration = acceleration[parent]
        if topology.joint_types[i] == JOINT_FREE:
            raise ValueError("free joint 只能位于根 body")
        if topology.joint_types[i] == JOINT_FIXED:
            omega[i] = parent_omega
            velocity[i] = parent_velocity + _cross(parent_omega, r)
            alpha[i] = parent_alpha
            acceleration[i] = (
                parent_acceleration
                + _cross(parent_alpha, r)
                + _cross(parent_omega, _cross(parent_omega, r))
            )
            continue
        axis = _quat_rotate(
            quat[:, i],
            torch.as_tensor(
                topology.joint_axes[i], dtype=qpos.dtype, device=qpos.device
            ),
        )
        axis = axis[:, None, :].expand(nenv, basis, 3)
        dof = topology.dof_addresses[i]
        qd = qvel_e[..., dof : dof + 1]
        qdd = qacc_e[:, dof : dof + 1, :].transpose(1, 2)
        if topology.joint_types[i] == JOINT_HINGE:
            anchor_offset = _quat_rotate(
                quat[:, i],
                torch.as_tensor(
                    topology.joint_anchors[i], dtype=qpos.dtype, device=qpos.device
                ),
            )[:, None, :].expand(nenv, basis, 3)
            lever = -anchor_offset
            joint_omega = axis * qd
            joint_alpha = axis * qdd
            omega[i] = parent_omega + joint_omega
            velocity[i] = (
                parent_velocity + _cross(parent_omega, r) + _cross(joint_omega, lever)
            )
            alpha[i] = parent_alpha + joint_alpha + _cross(parent_omega, joint_omega)
            acceleration[i] = (
                parent_acceleration
                + _cross(parent_alpha, r)
                + _cross(parent_omega, _cross(parent_omega, r))
                + _cross(joint_alpha, lever)
                + _cross(joint_omega, _cross(joint_omega, lever))
            )
        elif topology.joint_types[i] == JOINT_SLIDE:
            omega[i] = parent_omega
            velocity[i] = parent_velocity + _cross(parent_omega, r) + axis * qd
            alpha[i] = parent_alpha
            acceleration[i] = (
                parent_acceleration
                + _cross(parent_alpha, r)
                + _cross(parent_omega, _cross(parent_omega, r))
                + axis * qdd
            )
        else:
            raise ValueError(f"不支持的关节类型: {topology.joint_types[i]}")

    forces: list[torch.Tensor] = []
    moments: list[torch.Tensor] = []
    for i in range(topology.num_bodies):
        body_alpha = alpha[i]
        body_acceleration = acceleration[i]
        body_omega = omega[i]
        com = com_offset[:, i : i + 1].expand(nenv, basis, 3)
        inertia = inertia_world[:, i : i + 1].expand(nenv, basis, 3, 3)
        body_mass = mass[:, i : i + 1].expand(nenv, basis, 1)
        com_acceleration = (
            body_acceleration
            + _cross(body_alpha, com)
            + _cross(body_omega, _cross(body_omega, com))
        )
        gravity = torch.tensor([0.0, 0.0, 9.81], dtype=qpos.dtype, device=qpos.device)
        force = body_mass * (com_acceleration + gravity)
        com_velocity = velocity[i] + _cross(body_omega, com)
        inertia_omega = torch.matmul(inertia, body_omega.unsqueeze(-1)).squeeze(-1)
        moment = (
            torch.matmul(inertia, body_alpha.unsqueeze(-1)).squeeze(-1)
            + _cross(body_omega, inertia_omega)
            + _cross(com, force)
            + _cross(_cross(body_omega, com), body_mass * com_velocity)
        )
        forces.append(force)
        moments.append(moment)

    jacp, jacr = jacobian_npu(qpos, topology)
    force_stack = torch.stack(forces, dim=1)
    moment_stack = torch.stack(moments, dim=1)
    output = torch.einsum("nbdv,nbkd->nvk", jacp, force_stack)
    output = output + torch.einsum("nbdv,nbkd->nvk", jacr, moment_stack)
    armature = torch.as_tensor(
        topology.dof_armature, dtype=qpos.dtype, device=qpos.device
    )
    output = output + armature[None, :, None] * qacc
    return output


def rnea_npu(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    qacc: torch.Tensor,
    topology: Q1Topology,
) -> torch.Tensor:
    """Batched RNEA on NPU, returning M(q)qacc + C(q,qvel)."""
    if qacc.ndim != 2:
        raise ValueError("qacc 必须为 (N,nv)")
    return _rnea_impl(qpos, qvel, qacc.unsqueeze(-1), topology).squeeze(-1)


def mass_matrix_npu(qpos: torch.Tensor, topology: Q1Topology) -> torch.Tensor:
    """Dense mass matrix on NPU computed from RNEA basis accelerations."""
    nenv = _validate(
        qpos,
        torch.zeros((qpos.shape[0], Q1_NV), dtype=qpos.dtype, device=qpos.device),
        topology,
    )
    basis = torch.eye(Q1_NV, dtype=qpos.dtype).to(qpos.device)
    qacc = basis[None].expand(nenv, Q1_NV, Q1_NV)
    qvel = torch.zeros((nenv, Q1_NV), dtype=qpos.dtype, device=qpos.device)
    bias = _rnea_impl(
        qpos,
        qvel,
        torch.zeros((nenv, Q1_NV, 1), dtype=qpos.dtype, device=qpos.device),
        topology,
    )
    return _rnea_impl(qpos, qvel, qacc, topology) - bias


def jacobian_npu(
    qpos: torch.Tensor,
    topology: Q1Topology,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame body-origin Jacobians on NPU."""
    nenv = _validate(
        qpos,
        torch.zeros((qpos.shape[0], Q1_NV), dtype=qpos.dtype, device=qpos.device),
        topology,
    )
    poses = batched_fk_npu(qpos, topology)
    pos = poses[..., :3]
    quat = poses[..., 3:7]
    jacp = torch.zeros(
        (nenv, topology.num_bodies, 3, Q1_NV), dtype=qpos.dtype, device=qpos.device
    )
    jacr = torch.zeros_like(jacp)
    identity = torch.eye(3, dtype=qpos.dtype).to(qpos.device)
    jacp[:, :, :, 0:3] = identity
    root_rotation = _quat_matrix(quat[:, 0])
    jacr[:, :, :, 3:6] = root_rotation[:, None, :, :].expand(
        nenv, topology.num_bodies, 3, 3
    )
    root_pos = pos[:, 0:1]
    for i in range(topology.num_bodies):
        for axis_index in range(3):
            axis = root_rotation[:, :, axis_index]
            jacp[:, i, :, 3 + axis_index] = _cross(axis, pos[:, i] - root_pos[:, 0])
        ancestor = i
        while ancestor >= 0:
            if topology.joint_types[ancestor] == JOINT_HINGE:
                axis = _quat_rotate(
                    quat[:, ancestor],
                    torch.as_tensor(
                        topology.joint_axes[ancestor],
                        dtype=qpos.dtype,
                        device=qpos.device,
                    ),
                )
                anchor = pos[:, ancestor] + _quat_rotate(
                    quat[:, ancestor],
                    torch.as_tensor(
                        topology.joint_anchors[ancestor],
                        dtype=qpos.dtype,
                        device=qpos.device,
                    ),
                )
                jacp[:, i, :, topology.dof_addresses[ancestor]] = _cross(
                    axis, pos[:, i] - anchor
                )
                jacr[:, i, :, topology.dof_addresses[ancestor]] = axis
            elif topology.joint_types[ancestor] == JOINT_SLIDE:
                axis = _quat_rotate(
                    quat[:, ancestor],
                    torch.as_tensor(
                        topology.joint_axes[ancestor],
                        dtype=qpos.dtype,
                        device=qpos.device,
                    ),
                )
                jacp[:, i, :, topology.dof_addresses[ancestor]] = axis
            ancestor = topology.parents[ancestor]
    return jacp, jacr
