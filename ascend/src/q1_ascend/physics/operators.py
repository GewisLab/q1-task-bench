"""Public Q1 physics operator API with explicit CPU/NPU boundaries."""

from __future__ import annotations

import numpy as np
import torch

from .kernels.common import HAS_TRITON
from .reference import (
    batched_fk_cpu,
    batched_fk_mujoco,
    explicit_integrate_positions_cpu,
)
from .topology import (
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_HINGE,
    JOINT_SLIDE,
    Q1_NQ,
    Q1_NUM_ACTUATED_JOINTS,
    Q1_NUM_ROBOT_BODIES,
    Q1_NV,
    Q1Topology,
)


def _validate_npu_tensor(
    tensor: torch.Tensor,
    name: str,
    shape: tuple[int, ...],
    device: torch.device | None = None,
) -> None:
    if not isinstance(tensor, torch.Tensor) or not tensor.is_npu:
        raise ValueError(f"{name} 必须为 NPU tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} 必须为 float32，实际 {tensor.dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} 形状必须为 {shape}，实际 {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} 必须为连续 tensor")
    if device is not None and tensor.device != device:
        raise ValueError(f"{name} 必须与 qpos 位于同一 NPU 设备")


def batched_fk_npu(
    qpos: torch.Tensor,
    topology: Q1Topology,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched FK on NPU. Raises instead of silently falling back to CPU."""
    if not HAS_TRITON:
        raise RuntimeError("请求 NPU FK，但 Triton Ascend 不可用")
    if not isinstance(qpos, torch.Tensor):
        raise TypeError("qpos 必须为 NPU tensor")
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {tuple(qpos.shape)}")
    _validate_npu_tensor(qpos, "qpos", (qpos.shape[0], Q1_NQ))
    n = qpos.shape[0]
    if n == 0:
        raise ValueError("qpos 批次不能为空")
    expected = (n, topology.num_bodies, 7)
    if out is None:
        out = torch.empty(expected, dtype=torch.float32, device=qpos.device)
    _validate_npu_tensor(out, "out", expected, device=qpos.device)

    from .kernels.fk import _batched_fk_kernel

    constants = {
        name: torch.as_tensor(value, dtype=torch.float32, device=qpos.device)
        for name, value in (
            ("body_pos", topology.body_pos),
            ("body_quat", topology.body_quat),
            ("joint_anchors", topology.joint_anchors),
            ("joint_axes", topology.joint_axes),
        )
    }
    _batched_fk_kernel[(n,)](
        qpos,
        constants["body_pos"],
        constants["body_quat"],
        constants["joint_anchors"],
        constants["joint_axes"],
        out,
        PARENTS=topology.parents,
        JOINT_TYPES=topology.joint_types,
        QPOS_ADDRESSES=topology.qpos_addresses,
        NUM_BODIES=topology.num_bodies,
    )
    return out


def explicit_integrate_positions_npu(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    dt: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Explicit position integration on NPU; not a full mj_step replacement."""
    if not HAS_TRITON:
        raise RuntimeError("请求 NPU integration，但 Triton Ascend 不可用")
    if not isinstance(qpos, torch.Tensor):
        raise TypeError("qpos 必须为 NPU tensor")
    if qpos.ndim != 2 or qpos.shape[1] != Q1_NQ:
        raise ValueError(f"qpos 必须为 (N,{Q1_NQ})，实际 {tuple(qpos.shape)}")
    _validate_npu_tensor(qpos, "qpos", (qpos.shape[0], Q1_NQ))
    if qpos.shape[0] == 0:
        raise ValueError("qpos 批次不能为空")
    _validate_npu_tensor(qvel, "qvel", (qpos.shape[0], Q1_NV), device=qpos.device)
    if not np.isfinite(dt) or dt < 0:
        raise ValueError("dt 必须为有限非负数")
    if out is None:
        out = torch.empty_like(qpos)
    _validate_npu_tensor(out, "out", (qpos.shape[0], Q1_NQ), device=qpos.device)

    from .kernels.integration import _explicit_integrate_kernel

    _explicit_integrate_kernel[(qpos.shape[0],)](qpos, qvel, out, float(dt))
    return out


__all__ = [
    "HAS_TRITON",
    "JOINT_FIXED",
    "JOINT_FREE",
    "JOINT_HINGE",
    "JOINT_SLIDE",
    "Q1_NQ",
    "Q1_NUM_ACTUATED_JOINTS",
    "Q1_NUM_ROBOT_BODIES",
    "Q1_NV",
    "Q1Topology",
    "batched_fk_cpu",
    "batched_fk_mujoco",
    "batched_fk_npu",
    "explicit_integrate_positions_cpu",
    "explicit_integrate_positions_npu",
]
