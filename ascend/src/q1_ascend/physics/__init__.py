"""Ascend-native Q1 physics operator prototypes."""

from .constraint_solver import (
    projected_gradient_contact_cpu,
    projected_gradient_contact_npu,
)
from .dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
from .operators import (
    HAS_TRITON,
    Q1Topology,
    batched_fk_cpu,
    batched_fk_mujoco,
    batched_fk_npu,
    explicit_integrate_positions_cpu,
    explicit_integrate_positions_npu,
)

__all__ = [
    "HAS_TRITON",
    "Q1Topology",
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
