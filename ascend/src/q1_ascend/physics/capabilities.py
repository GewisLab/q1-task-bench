"""Explicit capability declarations for Q1 physics backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicsCapabilities:
    contact: bool = False
    self_collision: bool = False
    friction: bool = False
    ccd: bool = False
    warmstart: bool = False
    joint_limits: bool = True
    actuators: bool = True
    integrators: tuple[str, ...] = ("implicitfast",)
    solvers: tuple[str, ...] = ("active_set_qp",)
    dtypes: tuple[str, ...] = ("float32", "float64")
    devices: tuple[str, ...] = ("cpu", "npu")
    batched: bool = True

    def require(self, feature: str) -> None:
        supported = getattr(self, feature, None)
        if not isinstance(supported, bool):
            raise KeyError(f"未知物理能力: {feature}")
        if not supported:
            raise NotImplementedError(f"当前 Q1 物理后端不支持 {feature}")


NO_CONTACT_CAPABILITIES = PhysicsCapabilities(
    dtypes=("float64",),
    devices=("cpu",),
    batched=False,
)
NPU_NO_CONTACT_CAPABILITIES = PhysicsCapabilities(
    dtypes=("float32",),
    devices=("npu",),
    batched=True,
)
OFFICIAL_MUJOCO_CAPABILITIES = PhysicsCapabilities(
    contact=True,
    self_collision=True,
    friction=True,
    ccd=True,
    warmstart=True,
    integrators=("euler", "rk4", "implicit", "implicitfast"),
    solvers=("newton", "cg", "pgs"),
    dtypes=("float64",),
    devices=("cpu",),
    batched=False,
)
