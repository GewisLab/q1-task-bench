"""Batched rigid-body dynamics operators executed through torch_npu/CANN.

The implementations use FP32 SoA tensors on NPU and are validated against
MuJoCo 3.7 FP64 reference APIs. They do not replace contact or constraint solve.
"""

from __future__ import annotations

import weakref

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


def _validate_qpos(qpos: torch.Tensor, topology: Q1Topology) -> int:
    if not isinstance(qpos, torch.Tensor) or not qpos.is_npu:
        raise ValueError("qpos 必须为 NPU tensor")
    if qpos.dtype != torch.float32:
        raise ValueError("qpos 必须为 float32")
    if qpos.ndim != 2 or qpos.shape[1] != 29:
        raise ValueError("qpos 形状必须为 (N,29)")
    if qpos.shape[0] == 0:
        raise ValueError("qpos 批次不能为空")
    if not qpos.is_contiguous():
        raise ValueError("qpos 必须为连续 tensor")
    if topology.num_bodies != 26:
        raise ValueError("当前动力学算子仅支持 Q1 26 body 拓扑")
    return qpos.shape[0]


def _validate(qpos: torch.Tensor, qvel: torch.Tensor, topology: Q1Topology) -> int:
    nenv = _validate_qpos(qpos, topology)
    if not isinstance(qvel, torch.Tensor) or not qvel.is_npu:
        raise ValueError("qvel 必须为 NPU tensor")
    if qvel.dtype != torch.float32:
        raise ValueError("qvel 必须为 float32")
    if qvel.shape != (nenv, Q1_NV):
        raise ValueError("qvel 形状必须为 (N,28)")
    if not qvel.is_contiguous():
        raise ValueError("qvel 必须为连续 tensor")
    if qvel.device != qpos.device:
        raise ValueError("qvel 必须与 qpos 位于同一 NPU 设备")
    return nenv


_CONSTANT_CACHE: dict[tuple[int, str], tuple[weakref.ReferenceType, dict[str, torch.Tensor]]] = {}


def _constants(topology: Q1Topology, device: torch.device) -> dict[str, torch.Tensor]:
    key = (id(topology), str(device))
    cached = _CONSTANT_CACHE.get(key)
    if cached is not None and cached[0]() is topology:
        return cached[1]
    values = {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in (
            ("body_pos", topology.body_pos),
            ("body_quat", topology.body_quat),
            ("body_iquat", topology.body_iquat),
            ("body_inertia", topology.body_inertia),
            ("body_mass", topology.body_mass),
            ("body_ipos", topology.body_ipos),
            ("joint_axes", topology.joint_axes),
            ("joint_anchors", topology.joint_anchors),
            ("dof_armature", topology.dof_armature),
        )
    }
    values["gravity"] = torch.tensor([0.0, 0.0, 9.81], dtype=torch.float32, device=device)
    values["basis"] = torch.eye(Q1_NV, dtype=torch.float32, device=device)

    def cleanup(_ref, key=key):
        _CONSTANT_CACHE.pop(key, None)

    _CONSTANT_CACHE[key] = (weakref.ref(topology, cleanup), values)
    return values


def _world_inertia(
    quat: torch.Tensor,
    constants: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    body_iquat = constants["body_iquat"]
    inertia = constants["body_inertia"]
    mass = constants["body_mass"]
    ipos = constants["body_ipos"]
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
    constants = _constants(topology, qpos.device)
    inertia_world, com_offset, mass = _world_inertia(quat, constants)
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
        axis = _quat_rotate(quat[:, i], constants["joint_axes"][i])
        axis = axis[:, None, :].expand(nenv, basis, 3)
        dof = topology.dof_addresses[i]
        qd = qvel_e[..., dof : dof + 1]
        qdd = qacc_e[:, dof : dof + 1, :].transpose(1, 2)
        if topology.joint_types[i] == JOINT_HINGE:
            anchor_offset = _quat_rotate(
                quat[:, i], constants["joint_anchors"][i]
            )[:, None, :].expand(nenv, basis, 3)
            lever = -anchor_offset
            joint_r = r + anchor_offset
            joint_omega = axis * qd
            joint_alpha = axis * qdd
            omega[i] = parent_omega + joint_omega
            velocity[i] = (
                parent_velocity
                + _cross(parent_omega, joint_r)
                + _cross(joint_omega, lever)
            )
            alpha[i] = parent_alpha + joint_alpha + _cross(parent_omega, joint_omega)
            acceleration[i] = (
                parent_acceleration
                + _cross(parent_alpha, joint_r)
                + _cross(parent_omega, _cross(parent_omega, joint_r))
                + _cross(joint_alpha, lever)
                + _cross(joint_omega, _cross(joint_omega, lever))
                + 2.0 * _cross(parent_omega, _cross(joint_omega, lever))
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
                + 2.0 * _cross(parent_omega, axis * qd)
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
        force = body_mass * (com_acceleration + constants["gravity"])
        inertia_omega = torch.matmul(inertia, body_omega.unsqueeze(-1)).squeeze(-1)
        moment = (
            torch.matmul(inertia, body_alpha.unsqueeze(-1)).squeeze(-1)
            + _cross(body_omega, inertia_omega)
            + _cross(com, force)
        )
        forces.append(force)
        moments.append(moment)

    jacp, jacr = jacobian_npu(qpos, topology, poses=poses)
    force_stack = torch.stack(forces, dim=1)
    moment_stack = torch.stack(moments, dim=1)
    output = torch.einsum("nbdv,nbkd->nvk", jacp, force_stack)
    output = output + torch.einsum("nbdv,nbkd->nvk", jacr, moment_stack)
    return output


def _rnea_npu_impl(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    qacc: torch.Tensor,
    topology: Q1Topology,
    zero_gravity: bool,
) -> torch.Tensor:
    """Fused NPU RNEA matching MuJoCo mj_rne (excluding armature)."""
    nenv = _validate(qpos, qvel, topology)
    if (
        not isinstance(qacc, torch.Tensor)
        or not qacc.is_npu
        or qacc.dtype != torch.float32
        or qacc.device != qpos.device
        or qacc.shape != (nenv, Q1_NV)
        or not qacc.is_contiguous()
    ):
        raise ValueError("qacc 必须为同设备 float32 (N,nv) NPU tensor")
    from .kernels.common import HAS_TRITON

    if not HAS_TRITON:
        raise RuntimeError("请求 NPU RNEA，但 Triton Ascend 不可用")
    from .kernels.rnea import _rnea_kernel

    constants = _constants(topology, qpos.device)
    shape = (nenv, topology.num_bodies, 3)
    poses = torch.empty((nenv, topology.num_bodies, 7), dtype=qpos.dtype, device=qpos.device)
    omega = torch.empty(shape, dtype=qpos.dtype, device=qpos.device)
    velocity = torch.empty_like(omega)
    alpha = torch.empty_like(omega)
    acceleration = torch.empty_like(omega)
    force = torch.empty_like(omega)
    moment = torch.empty_like(omega)
    out = torch.zeros((nenv, Q1_NV), dtype=qpos.dtype, device=qpos.device)
    _rnea_kernel[(nenv,)](
        qpos,
        qvel,
        qacc,
        constants["body_pos"],
        constants["body_quat"],
        constants["joint_anchors"],
        constants["joint_axes"],
        constants["body_mass"],
        constants["body_inertia"],
        constants["body_ipos"],
        constants["body_iquat"],
        poses,
        omega,
        velocity,
        alpha,
        acceleration,
        force,
        moment,
        out,
        0.0 if zero_gravity else 9.81,
        PARENTS=topology.parents,
        JOINT_TYPES=topology.joint_types,
        QPOS_ADDRESSES=topology.qpos_addresses,
        DOF_ADDRESSES=topology.dof_addresses,
        NUM_BODIES=topology.num_bodies,
    )
    return out


def rnea_npu(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    qacc: torch.Tensor,
    topology: Q1Topology,
) -> torch.Tensor:
    """Fused NPU RNEA matching MuJoCo mj_rne (excluding armature)."""
    return _rnea_npu_impl(qpos, qvel, qacc, topology, zero_gravity=False)


def mass_matrix_npu(qpos: torch.Tensor, topology: Q1Topology) -> torch.Tensor:
    """Dense mass matrix on NPU from 28 fused RNEA basis evaluations."""
    nenv = _validate_qpos(qpos, topology)
    constants = _constants(topology, qpos.device)
    qvel = torch.zeros((nenv, Q1_NV), dtype=qpos.dtype, device=qpos.device)
    columns = [
        _rnea_npu_impl(qpos, qvel, constants["basis"][dof].repeat(nenv, 1), topology, zero_gravity=True)
        for dof in range(Q1_NV)
    ]
    return torch.stack(columns, dim=2) + torch.diag_embed(constants["dof_armature"])[None]


def _skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(
        v.shape[:-1] + (3, 3)
    )


def mass_matrix_crba_npu(qpos: torch.Tensor, topology: Q1Topology) -> torch.Tensor:
    """Dense mass matrix from a batched composite-rigid-body recursion."""
    nenv = _validate_qpos(qpos, topology)
    constants = _constants(topology, qpos.device)
    poses = batched_fk_npu(qpos, topology)
    quat = poses[..., 3:7]
    body_rotation = _quat_matrix(_quat_mul(quat, constants["body_iquat"][None]))
    inertia_world = (
        body_rotation
        @ torch.diag_embed(constants["body_inertia"])[None]
        @ body_rotation.transpose(-1, -2)
    )
    com = _quat_rotate(quat, constants["body_ipos"][None])
    mass = constants["body_mass"][None]
    com_outer = com[..., :, None] * com[..., None, :]
    rotational = inertia_world + mass[..., None, None] * (
        (com * com).sum(-1)[..., None, None] * torch.eye(3, device=qpos.device)
        - com_outer
    )
    coupling = mass[..., None, None] * _skew(com)
    spatial = torch.zeros(
        (nenv, topology.num_bodies, 6, 6), dtype=qpos.dtype, device=qpos.device
    )
    spatial[..., :3, :3] = rotational
    spatial[..., :3, 3:] = coupling
    spatial[..., 3:, :3] = -coupling
    spatial[..., 3:, 3:] = mass[..., None, None] * torch.eye(3, device=qpos.device)

    motion = torch.zeros(
        (nenv, topology.num_bodies, 6, Q1_NV), dtype=qpos.dtype, device=qpos.device
    )
    root = topology.joint_types.index(JOINT_FREE)
    motion[:, root, 3:, :3] = torch.eye(3, device=qpos.device)
    motion[:, root, :3, 3:6] = _quat_matrix(quat[:, root])
    for body, joint_type in enumerate(topology.joint_types):
        if joint_type not in (JOINT_HINGE, JOINT_SLIDE):
            continue
        axis = _quat_rotate(quat[:, body], constants["joint_axes"][body])
        dof = topology.dof_addresses[body]
        if joint_type == JOINT_HINGE:
            anchor = _quat_rotate(quat[:, body], constants["joint_anchors"][body])
            linear = _cross(axis, -anchor)
            motion[:, body, :3, dof] = axis
            motion[:, body, 3:, dof] = linear
        else:
            motion[:, body, 3:, dof] = axis

    transforms = {}
    for body in range(topology.num_bodies - 1, -1, -1):
        parent = topology.parents[body]
        if parent < 0:
            continue
        offset = poses[:, body, :3] - poses[:, parent, :3]
        transform = torch.eye(6, dtype=qpos.dtype, device=qpos.device).expand(nenv, -1, -1).clone()
        transform[:, 3:, :3] = -_skew(offset)
        transforms[body] = transform
        spatial[:, parent] = spatial[:, parent] + (
            transform.transpose(-1, -2) @ spatial[:, body] @ transform
        )

    projected = spatial @ motion
    out = torch.zeros((nenv, Q1_NV, Q1_NV), dtype=qpos.dtype, device=qpos.device)
    for body in range(topology.num_bodies - 1, -1, -1):
        out = out + motion[:, body].transpose(-1, -2) @ projected[:, body]
        parent = topology.parents[body]
        if parent >= 0:
            projected[:, parent] = projected[:, parent] + (
                transforms[body].transpose(-1, -2) @ projected[:, body]
            )
    upper = torch.triu(out)
    out = upper + torch.triu(out, diagonal=1).transpose(-1, -2)
    return out + torch.diag_embed(constants["dof_armature"])[None]


def jacobian_npu(
    qpos: torch.Tensor,
    topology: Q1Topology,
    poses: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame body-origin Jacobians, optionally reusing FK poses."""
    nenv = _validate_qpos(qpos, topology)
    if poses is None:
        poses = batched_fk_npu(qpos, topology)
    if (
        not isinstance(poses, torch.Tensor)
        or not poses.is_npu
        or poses.dtype != torch.float32
        or poses.device != qpos.device
        or poses.shape != (nenv, topology.num_bodies, 7)
        or not poses.is_contiguous()
    ):
        raise ValueError("poses 必须为同设备 float32 (N,26,7) NPU tensor")
    from .kernels.common import HAS_TRITON

    if not HAS_TRITON:
        raise RuntimeError("请求 NPU Jacobian，但 Triton Ascend 不可用")
    from .kernels.jacobian import _jacobian_kernel

    constants = _constants(topology, qpos.device)
    jacp = torch.zeros(
        (nenv, topology.num_bodies, 3, Q1_NV), dtype=qpos.dtype, device=qpos.device
    )
    jacr = torch.zeros_like(jacp)
    root_rotation = _quat_matrix(poses[:, 0, 3:7])
    jacr[:, :, :, 3:6] = root_rotation[:, None].expand(
        nenv, topology.num_bodies, 3, 3
    )
    is_ancestor = []
    for body in range(topology.num_bodies):
        path = set()
        ancestor = body
        while ancestor >= 0:
            path.add(ancestor)
            ancestor = topology.parents[ancestor]
        is_ancestor.append(tuple(candidate in path for candidate in range(topology.num_bodies)))
    _jacobian_kernel[(nenv,)](
        poses,
        constants["joint_anchors"],
        constants["joint_axes"],
        jacp,
        jacr,
        PARENTS=topology.parents,
        JOINT_TYPES=topology.joint_types,
        DOF_ADDRESSES=topology.dof_addresses,
        IS_ANCESTOR=tuple(is_ancestor),
        NUM_BODIES=topology.num_bodies,
    )
    return jacp, jacr
