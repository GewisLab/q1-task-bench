"""mjlab-style dataclass configuration for the fixed-Q1 physics adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..contracts import DECIMATION, SIM_DT
from .actuator import Q1Actuator
from .spec import Q1Spec
from .topology import Q1Topology


@dataclass(frozen=True)
class Q1SpecCfg:
    xml_path: str | Path

    def build(self, model: Any) -> Q1Spec:
        return Q1Spec.from_model(model, self.xml_path)


@dataclass(frozen=True)
class EntityCfg:
    body_ids: tuple[int, ...] | None = None

    def build(self, model: Any) -> Q1Topology:
        body_ids = self.body_ids
        if body_ids is None:
            import mujoco

            terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
            body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
        return Q1Topology.from_model(model, body_ids)


@dataclass(frozen=True)
class ActuatorCfg:
    action_scale: float = 0.25

    def build(self, model: Any) -> Q1Actuator:
        return Q1Actuator(model, action_scale=self.action_scale)


@dataclass(frozen=True)
class SimulationCfg:
    backend: str = "fp64_oracle"
    device: str = "cpu"
    dt: float = SIM_DT
    decimation: int = DECIMATION

    def build(self, model: Any, topology: Q1Topology):
        if self.backend == "fp64_oracle":
            from .fp64_oracle import FPOracle

            return FPOracle(model, dt=self.dt, decimation=self.decimation)
        if self.backend == "npu_no_contact":
            from .no_contact import NoContactStepper

            return NoContactStepper(
                model,
                topology,
                device=self.device,
                dt=self.dt,
                decimation=self.decimation,
            )
        raise ValueError("backend 必须为 fp64_oracle 或 npu_no_contact")
