"""Vendor-neutral physics backend contract proposed for mjlab.

The protocol intentionally does not depend on Torch, Warp, CUDA, or Ascend.
Adapters expose batched array-like views and declare unsupported capabilities
explicitly instead of silently emulating them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class UnsupportedCapabilityError(RuntimeError):
    """Raised when a caller requests a capability the backend cannot provide."""


@dataclass(frozen=True)
class BackendCapabilities:
    batched: bool = True
    contacts: bool = True
    constraints: bool = True
    sensors: bool = True
    cuda_graph: bool = False
    deterministic: bool = True


@dataclass(frozen=True)
class ModelInfo:
    nq: int
    nv: int
    nu: int
    nbody: int
    njnt: int
    timestep: float
    integrator: str
    solver: str


@runtime_checkable
class DataView(Protocol):
    """Batched array-like state view returned by a physics backend."""

    qpos: Any
    qvel: Any
    qacc: Any
    ctrl: Any
    xpos: Any
    xquat: Any
    cvel: Any
    xfrc_applied: Any
    ncon: Any
    nefc: Any
    solver_niter: Any
    sensordata: Any


@runtime_checkable
class PhysicsBackend(Protocol):
    """Minimal interface required by mjlab's environment loop."""

    capabilities: BackendCapabilities
    model_info: ModelInfo
    num_envs: int
    device: str

    def data_view(self) -> DataView: ...

    def step(self) -> None:
        """Advance one physics timestep for all environments."""

    def forward(self) -> None:
        """Refresh derived state without integrating time."""

    def reset(self, env_ids: Any | None = None) -> None:
        """Reset all environments or the selected indices."""

    def write_state(
        self,
        *,
        qpos: Any | None = None,
        qvel: Any | None = None,
        ctrl: Any | None = None,
        xfrc_applied: Any | None = None,
    ) -> None:
        """Write state arrays without performing a physics step."""

    def close(self) -> None:
        """Release backend resources."""


def require_capability(backend: PhysicsBackend, capability: str) -> None:
    if not hasattr(backend.capabilities, capability):
        raise ValueError(f"未知 backend capability: {capability}")
    if not bool(getattr(backend.capabilities, capability)):
        raise UnsupportedCapabilityError(f"backend 不支持 capability: {capability}")
