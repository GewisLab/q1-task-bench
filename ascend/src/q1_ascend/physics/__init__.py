"""Ascend-native Q1 physics operator prototypes and official-style adapters."""

from .actuator import Q1Actuator
from .capabilities import (
    NO_CONTACT_CAPABILITIES,
    NPU_NO_CONTACT_CAPABILITIES,
    OFFICIAL_MUJOCO_CAPABILITIES,
    PhysicsCapabilities,
)
from .config import ActuatorCfg, EntityCfg, Q1SpecCfg, SimulationCfg
from .constraint_solver import (
    projected_gradient_contact_cpu,
    projected_gradient_contact_npu,
)
from .dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
from .fp64_oracle import FPOracle, StepResult
from .operators import (
    HAS_TRITON,
    Q1Topology,
    batched_fk_cpu,
    batched_fk_mujoco,
    batched_fk_npu,
    explicit_integrate_positions_cpu,
    explicit_integrate_positions_npu,
)
from .spec import Q1Spec

__all__ = [
    "HAS_TRITON",
    "NO_CONTACT_CAPABILITIES",
    "NPU_NO_CONTACT_CAPABILITIES",
    "OFFICIAL_MUJOCO_CAPABILITIES",
    "ActuatorCfg",
    "EntityCfg",
    "FPOracle",
    "PhysicsCapabilities",
    "Q1Actuator",
    "Q1Spec",
    "Q1SpecCfg",
    "Q1Topology",
    "SimulationCfg",
    "StepResult",
    "batched_fk_cpu",
    "batched_fk_mujoco",
    "batched_fk_npu",
    "explicit_integrate_positions_cpu",
    "explicit_integrate_positions_npu",
    "jacobian_npu",
    "mass_matrix_npu",
    "projected_gradient_contact_cpu",
    "projected_gradient_contact_npu",
    "rnea_npu",
]
