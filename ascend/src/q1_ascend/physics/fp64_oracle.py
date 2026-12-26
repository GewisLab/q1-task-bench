"""Independent FP64 no-contact dynamics oracle for the fixed Q1 model.

MuJoCo supplies only the unconstrained inertial/actuation terms. Joint-limit
constraints, the QP solve, ImplicitFast velocity advance and position update are
implemented here so they can be validated before an NPU port.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ..contracts import ACTION_SCALE, DECIMATION, DEFAULT_JOINT_POS, SIM_DT
from .limits import impedance as _impedance
from .limits import solve_limit_qp as _solve_limit_qp
from .topology import Q1_NQ, Q1_NV


@dataclass
class StepResult:
    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    qfrc_constraint: np.ndarray
    constraint_force: np.ndarray
    limit_joint_ids: np.ndarray
    limit_sides: np.ndarray
    limit_distance: np.ndarray
    limit_aref: np.ndarray
    kkt_residual: float


class FPOracle:
    """FP64 fixed-Q1 no-contact stepper with explicit joint-limit constraints."""

    def __init__(
        self,
        model: Any,
        dt: float = SIM_DT,
        decimation: int = DECIMATION,
    ) -> None:
        if (model.nq, model.nv) != (Q1_NQ, Q1_NV):
            raise ValueError("FPOracle 仅支持固定 Q1 nq=29/nv=28 模型")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt 必须为有限正数")
        if decimation < 1:
            raise ValueError("decimation 必须 >= 1")
        self.model = model
        self.dt = float(dt)
        self.decimation = int(decimation)
        self._diagnostic_model = copy.deepcopy(model)
        self._diagnostic_model.opt.disableflags |= int(
            mujoco.mjtDisableBit.mjDSBL_CONTACT
            | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
            | mujoco.mjtDisableBit.mjDSBL_SENSOR
        )
        self._data = mujoco.MjData(self._diagnostic_model)
        self._constraint_model = copy.deepcopy(model)
        self._constraint_model.opt.disableflags |= int(
            mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_SENSOR
        )
        self._constraint_data = mujoco.MjData(self._constraint_model)
        self._regularization = np.empty(0, dtype=np.float64)
        self.actuator_ids = np.asarray(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in DEFAULT_JOINT_POS],
            dtype=np.int64,
        )
        if np.any(self.actuator_ids < 0):
            raise ValueError("Q1 position actuator 不完整")
        joint_ids = np.asarray(model.actuator_trnid[self.actuator_ids, 0], dtype=np.int64)
        dofs = np.asarray(model.jnt_dofadr[joint_ids], dtype=np.int64)
        self._actuator_dofs = dofs
        if sorted(dofs.tolist()) != list(range(6, 28)):
            raise ValueError("Q1 actuator 必须完整覆盖 22 个 hinge dof")
        self.default_joint = np.asarray(
            [DEFAULT_JOINT_POS[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(i))] for i in joint_ids],
            dtype=np.float64,
        )
        damping = np.asarray(model.dof_damping, dtype=np.float64).copy()
        damping[dofs] += -np.asarray(model.actuator_biasprm[self.actuator_ids, 2], dtype=np.float64)
        self._step_implicit_damping = damping.copy()
        self._limits = []
        for joint_id in range(model.njnt):
            if not model.jnt_limited[joint_id]:
                continue
            self._limits.append(
                (
                    joint_id,
                    int(model.jnt_qposadr[joint_id]),
                    int(model.jnt_dofadr[joint_id]),
                    float(model.jnt_range[joint_id, 0]),
                    float(model.jnt_range[joint_id, 1]),
                    float(model.jnt_margin[joint_id]),
                    np.asarray(model.jnt_solref[joint_id], dtype=np.float64).copy(),
                    np.asarray(model.jnt_solimp[joint_id], dtype=np.float64).copy(),
                )
            )
        self.qpos: np.ndarray | None = None
        self.qvel: np.ndarray | None = None
        self.last_result: StepResult | None = None
        self.diagnostic_forward_count = 0
        self.constraint_forward_count = 0
        self.qp_count = 0
        self.linear_solve_count = 0

    def reset(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        qpos = np.asarray(qpos, dtype=np.float64)
        qvel = np.asarray(qvel, dtype=np.float64)
        if qpos.shape != (Q1_NQ,) or qvel.shape != (Q1_NV,):
            raise ValueError(f"qpos/qvel 形状必须为 ({Q1_NQ},)/({Q1_NV},)")
        if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
            raise ValueError("qpos/qvel 必须有限")
        self.qpos = qpos.copy()
        self.qvel = qvel.copy()
        self.last_result = None

    def _require_state(self) -> None:
        if self.qpos is None or self.qvel is None:
            raise RuntimeError("必须先调用 reset")

    def _smooth_terms(self, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._require_state()
        self._data.qpos[:] = self.qpos
        self._data.qvel[:] = self.qvel
        self._data.ctrl[:] = 0.0
        self._data.ctrl[self.actuator_ids] = target
        mujoco.mj_forward(self._diagnostic_model, self._data)
        self.diagnostic_forward_count += 1
        actuator_force = np.asarray(self._data.actuator_force[self.actuator_ids], dtype=np.float64)
        low = np.asarray(self.model.actuator_forcerange[self.actuator_ids, 0], dtype=np.float64)
        high = np.asarray(self.model.actuator_forcerange[self.actuator_ids, 1], dtype=np.float64)
        saturated = (actuator_force <= low) | (actuator_force >= high)
        damping = np.asarray(self.model.dof_damping, dtype=np.float64).copy()
        actuator_damping = -np.asarray(self.model.actuator_biasprm[self.actuator_ids, 2], dtype=np.float64)
        damping[self._actuator_dofs] += np.where(saturated, 0.0, actuator_damping)
        self._step_implicit_damping = damping
        mass = np.empty((Q1_NV, Q1_NV), dtype=np.float64)
        mujoco.mj_fullM(self._diagnostic_model, mass, self._data.qM)
        rhs = self._data.qfrc_passive - self._data.qfrc_bias + self._data.qfrc_actuator
        return mass, rhs, self._data.qacc_smooth.copy()

    def _limit_constraints(
        self, mass: np.ndarray, qacc_smooth: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rows = []
        joint_ids = []
        sides = []
        distances = []
        references = []
        for joint_id, qpos_adr, dof_adr, low, high, margin, solref, solimp in self._limits:
            for side, limit in ((-1.0, low), (1.0, high)):
                distance = side * (limit - self.qpos[qpos_adr])
                if distance >= margin:
                    continue
                row = np.zeros(Q1_NV, dtype=np.float64)
                row[dof_adr] = -side
                timeconst = max(float(solref[0]), 2.0 * self.dt) if solref[0] > 0 else float(solref[0])
                dampratio = float(solref[1])
                dmax = float(solimp[1])
                if timeconst > 0:
                    stiffness = 1.0 / max(1e-15, dmax * dmax * timeconst * timeconst * dampratio * dampratio)
                    damping = 2.0 / max(1e-15, dmax * timeconst) if dampratio > 0 else -dampratio / max(1e-15, dmax)
                else:
                    stiffness = -timeconst / max(1e-15, dmax * dmax)
                    damping = -dampratio / max(1e-15, dmax)
                impedance = _impedance(distance - margin, solimp)
                aref = -damping * float(row @ self.qvel) - stiffness * impedance * (distance - margin)
                rows.append(row)
                joint_ids.append(joint_id)
                sides.append(side)
                distances.append(distance)
                references.append(aref)
        jacobian = np.asarray(rows, dtype=np.float64).reshape(-1, Q1_NV)
        aref = np.asarray(references, dtype=np.float64)
        if not rows:
            empty = np.empty(0, dtype=np.float64)
            return jacobian, aref, empty, empty, empty, empty, empty, empty
        self._constraint_data.qpos[:] = self.qpos
        self._constraint_data.qvel[:] = self.qvel
        self._constraint_data.ctrl[:] = 0.0
        mujoco.mj_forward(self._constraint_model, self._constraint_data)
        self.constraint_forward_count += 1
        self._regularization = np.asarray(
            self._constraint_data.efc_R[: self._constraint_data.nefc], dtype=np.float64
        ).copy()
        if self._regularization.size != len(rows):
            raise RuntimeError("独立限位行与 MuJoCo 正则化行数不一致")
        inverse_jacobian = np.linalg.solve(mass, jacobian.T)
        metric = jacobian @ inverse_jacobian + np.diag(self._regularization)
        linear = jacobian @ qacc_smooth - aref
        self.qp_count += 1
        force, kkt = _solve_limit_qp(metric, linear)
        return (
            jacobian,
            aref,
            force,
            np.asarray(joint_ids, dtype=np.int64),
            np.asarray(sides, dtype=np.float64),
            np.asarray(distances, dtype=np.float64),
            metric,
            np.asarray([kkt]),
        )

    def substep(self, target: np.ndarray) -> StepResult:
        self._require_state()
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (22,) or not np.isfinite(target).all():
            raise ValueError("target 必须为有限 (22,) 数组")
        mass, rhs, qacc_smooth = self._smooth_terms(target)
        (
            jacobian,
            aref,
            force,
            joint_ids,
            sides,
            distances,
            _metric,
            kkt,
        ) = self._limit_constraints(mass, qacc_smooth)
        qfrc_constraint = jacobian.T @ force
        if force.size:
            qacc = np.linalg.solve(mass, rhs + qfrc_constraint)
            self.linear_solve_count += 1
        else:
            qacc = qacc_smooth.copy()
        implicit_mass = mass + self.dt * np.diag(self._step_implicit_damping)
        implicit_qacc = np.linalg.solve(implicit_mass, rhs + qfrc_constraint)
        self.linear_solve_count += 1
        qvel = self.qvel + self.dt * implicit_qacc
        qpos = self.qpos.copy()
        mujoco.mj_integratePos(self.model, qpos, qvel, self.dt)
        self.qpos = qpos
        self.qvel = qvel
        self.last_result = StepResult(
            qpos=qpos.copy(),
            qvel=qvel.copy(),
            qacc=qacc.copy(),
            qfrc_constraint=qfrc_constraint.copy(),
            constraint_force=force.copy(),
            limit_joint_ids=joint_ids,
            limit_sides=sides,
            limit_distance=distances,
            limit_aref=aref,
            kkt_residual=float(kkt[0]) if kkt.size else 0.0,
        )
        return self.last_result

    def control_step(self, action: np.ndarray) -> StepResult:
        self._require_state()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (22,) or not np.isfinite(action).all():
            raise ValueError("action 必须为有限 (22,) 数组")
        target = self.default_joint + ACTION_SCALE * action
        result = self.last_result
        for _ in range(self.decimation):
            result = self.substep(target)
        return result
