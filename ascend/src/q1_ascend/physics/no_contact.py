"""Fixed-Q1 no-contact hybrid dynamics prototype.

This module deliberately excludes contacts, friction, CCD and warmstart. Joint
limits are included through the same FP64 active-set QP as the validated oracle.
MuJoCo remains the reference; the NPU path never silently falls back to CPU.
"""

from __future__ import annotations

import copy
from typing import Any

import mujoco
import numpy as np
import torch

from ..contracts import DECIMATION
from .actuator import Q1Actuator
from .dynamics import mass_matrix_crba_npu, mass_matrix_npu, rnea_npu
from .limits import impedance, solve_limit_qp
from .operators import explicit_integrate_positions_npu
from .topology import Q1_NQ, Q1_NV, Q1Topology


class NoContactStepper:
    """Batched semi-implicit no-contact stepper for the fixed Q1 model."""

    def __init__(
        self,
        model: Any,
        topology: Q1Topology,
        device: str = "npu:0",
        dt: float = 0.002,
        decimation: int = DECIMATION,
        mass_backend: str = "rnea",
    ) -> None:
        if (model.nq, model.nv) != (Q1_NQ, Q1_NV):
            raise ValueError("NoContactStepper 仅支持固定 Q1 nq=29/nv=28 模型")
        if model.nu < 22:
            raise ValueError("Q1 模型缺少 position actuator")
        if topology.num_bodies != 26:
            raise ValueError("NoContactStepper 仅支持 Q1 26 body 拓扑")
        if mass_backend not in {"rnea", "crba"}:
            raise ValueError("mass_backend 必须为 rnea 或 crba")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt 必须为有限正数")
        if decimation < 1:
            raise ValueError("decimation 必须 >= 1")
        self.model = model
        self.topology = topology
        self.device = torch.device(device)
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.mass_backend = mass_backend
        self.cpu_solve_count = 0

        self.actuator = Q1Actuator(model)
        self._constraint_actuator_ids = self.actuator.actuator_ids
        self.default_joint = self.actuator.default_joint_torch(self.device)
        parameters = self.actuator._torch_parameters(self.device)
        self._base_implicit_damping = parameters["base_damping"]
        self._actuator_damping = parameters["actuator_damping"]
        self._last_actuator_saturated = torch.zeros(22, dtype=torch.bool, device=self.device)
        self._constraint_model = copy.deepcopy(model)
        self._constraint_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self._constraint_data = mujoco.MjData(self._constraint_model)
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
        self.qpos: torch.Tensor | None = None
        self.qvel: torch.Tensor | None = None
        self.last_qacc: torch.Tensor | None = None
        self.last_qacc_smooth: torch.Tensor | None = None
        self.last_qacc_implicit: torch.Tensor | None = None
        self.last_kkt_residual = 0.0
        self.last_constraint_force = np.empty(0, dtype=np.float64)
        self.last_limit_joint_ids = np.empty(0, dtype=np.int64)
        self.last_limit_counts = np.zeros(0, dtype=np.int64)

    def _validate_state(self, value: torch.Tensor, name: str, width: int) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} 必须为 tensor")
        if not value.is_npu or value.device != self.device or value.dtype != torch.float32:
            raise ValueError(f"{name} 必须为同设备 float32 NPU tensor")
        if value.ndim != 2 or value.shape[1] != width or value.shape[0] == 0:
            raise ValueError(f"{name} 必须为非空 (N,{width}) tensor")
        if not value.is_contiguous():
            raise ValueError(f"{name} 必须为连续 tensor")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} 必须有限")
        return value

    def reset(self, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        self.qpos = self._validate_state(qpos, "qpos", Q1_NQ)
        self.qvel = self._validate_state(qvel, "qvel", Q1_NV)
        self.last_qacc = torch.zeros_like(self.qvel)
        self.last_qacc_smooth = torch.zeros_like(self.qvel)
        self.last_qacc_implicit = torch.zeros_like(self.qvel)
        self.last_kkt_residual = 0.0
        self.last_constraint_force = np.empty(0, dtype=np.float64)
        self.last_limit_joint_ids = np.empty(0, dtype=np.int64)
        self.last_limit_counts = np.zeros(0, dtype=np.int64)

    def _require_state(self) -> None:
        if self.qpos is None or self.qvel is None:
            raise RuntimeError("必须先调用 reset")

    def _actuation(self, target: torch.Tensor) -> torch.Tensor:
        self._require_state()
        if not isinstance(target, torch.Tensor):
            raise TypeError("target 必须为 tensor")
        if target.shape != (self.qpos.shape[0], 22):
            raise ValueError(f"target 必须为 (N,22)，实际 {tuple(target.shape)}")
        if not target.is_npu or target.device != self.device or target.dtype != torch.float32 or not target.is_contiguous():
            raise ValueError("target 必须为同设备连续 float32 NPU tensor")
        if not bool(torch.isfinite(target).all()):
            raise ValueError("target 必须有限")
        result, self._last_actuator_saturated = self.actuator.force_torch(
            self.qpos, self.qvel, target
        )
        return result

    def _implicit_damping(self) -> torch.Tensor:
        return self.actuator.implicit_damping_torch(
            self._last_actuator_saturated, self.device
        )

    def _limit_constraints(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        target: np.ndarray,
        mass: np.ndarray,
        qacc_smooth: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        self._constraint_data.qpos[:] = qpos
        self._constraint_data.qvel[:] = qvel
        self._constraint_data.ctrl[:] = 0.0
        self._constraint_data.ctrl[self._constraint_actuator_ids] = target
        mujoco.mj_forward(self._constraint_model, self._constraint_data)
        regularization = np.asarray(
            self._constraint_data.efc_R[: self._constraint_data.nefc], dtype=np.float64
        ).copy()
        rows = []
        joint_ids = []
        references = []
        for joint_id, qpos_adr, dof_adr, low, high, margin, solref, solimp in self._limits:
            for side, limit in ((-1.0, low), (1.0, high)):
                distance = side * (limit - qpos[qpos_adr])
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
                imp = impedance(distance - margin, solimp)
                aref = -damping * float(row @ qvel) - stiffness * imp * (distance - margin)
                rows.append(row)
                joint_ids.append(joint_id)
                references.append(aref)
        jacobian = np.asarray(rows, dtype=np.float64).reshape(-1, Q1_NV)
        if not rows:
            return np.zeros(Q1_NV, dtype=np.float64), 0.0, np.empty(0), np.empty(0, dtype=np.int64)
        if regularization.size != len(rows):
            raise RuntimeError("独立限位行与 MuJoCo 正则化行数不一致")
        metric = jacobian @ np.linalg.solve(mass, jacobian.T) + np.diag(regularization)
        linear = jacobian @ qacc_smooth - np.asarray(references, dtype=np.float64)
        force, kkt = solve_limit_qp(metric, linear)
        return jacobian.T @ force, kkt, force, np.asarray(joint_ids, dtype=np.int64)

    def substep(self, target: torch.Tensor) -> torch.Tensor:
        self._require_state()
        previous_qpos = self.qpos
        previous_qvel = self.qvel
        try:
            return self._substep_impl(target)
        except Exception:
            self.qpos = previous_qpos
            self.qvel = previous_qvel
            raise

    def _substep_impl(self, target: torch.Tensor) -> torch.Tensor:
        self._require_state()
        zero = torch.zeros_like(self.qvel)
        bias = rnea_npu(self.qpos, self.qvel, zero, self.topology)
        mass_function = mass_matrix_crba_npu if self.mass_backend == "crba" else mass_matrix_npu
        mass = mass_function(self.qpos, self.topology)
        rhs = self._actuation(target) - bias
        mass_np = mass.cpu().double().numpy()
        rhs_np = rhs.cpu().double().numpy()
        qpos_np = self.qpos.cpu().double().numpy()
        qvel_np = self.qvel.cpu().double().numpy()
        target_np = target.cpu().double().numpy()
        qacc_smooth = np.linalg.solve(mass_np, rhs_np[..., None])[..., 0]
        qfrc_constraint = np.zeros_like(rhs_np)
        forces = []
        joint_ids = []
        kkt = 0.0
        limit_counts = np.zeros(rhs_np.shape[0], dtype=np.int64)
        for env in range(rhs_np.shape[0]):
            env_qfrc, env_kkt, env_force, env_joint_ids = self._limit_constraints(
                qpos_np[env], qvel_np[env], target_np[env], mass_np[env], qacc_smooth[env]
            )
            qfrc_constraint[env] = env_qfrc
            kkt = max(kkt, env_kkt)
            forces.append(env_force)
            joint_ids.append(env_joint_ids)
            limit_counts[env] = env_joint_ids.size
        rhs_total = rhs_np + qfrc_constraint
        qacc_np = np.linalg.solve(mass_np, rhs_total[..., None])[..., 0]
        damping_np = self._implicit_damping().cpu().numpy()
        implicit_mass = mass_np + self.dt * np.stack([np.diag(row) for row in damping_np])
        implicit_qacc_np = np.linalg.solve(implicit_mass, rhs_total[..., None])[..., 0]
        self.cpu_solve_count += 3 * rhs_np.shape[0]
        qacc = torch.from_numpy(qacc_np.astype(np.float32)).to(self.device)
        qacc_smooth_tensor = torch.from_numpy(qacc_smooth.astype(np.float32)).to(self.device)
        implicit_qacc = torch.from_numpy(implicit_qacc_np.astype(np.float32)).to(self.device)
        self.qvel = self.qvel + self.dt * implicit_qacc
        self.qpos = explicit_integrate_positions_npu(self.qpos, self.qvel, self.dt)
        self.last_qacc = qacc
        self.last_qacc_smooth = qacc_smooth_tensor
        self.last_qacc_implicit = implicit_qacc
        self.last_kkt_residual = kkt
        self.last_constraint_force = np.concatenate(forces) if forces else np.empty(0)
        self.last_limit_joint_ids = np.concatenate(joint_ids) if joint_ids else np.empty(0, dtype=np.int64)
        self.last_limit_counts = limit_counts
        return qacc

    def control_step(self, action: torch.Tensor) -> torch.Tensor:
        self._require_state()
        if not isinstance(action, torch.Tensor):
            raise TypeError("action 必须为 tensor")
        if action.shape != (self.qpos.shape[0], 22):
            raise ValueError(f"action 必须为 (N,22)，实际 {tuple(action.shape)}")
        if not action.is_npu or action.device != self.device or action.dtype != torch.float32 or not action.is_contiguous():
            raise ValueError("action 必须为同设备连续 float32 NPU tensor")
        if not bool(torch.isfinite(action).all()):
            raise ValueError("action 必须有限")
        target = self.actuator.target_torch(action, self.device)
        qacc = self.last_qacc
        for _ in range(self.decimation):
            qacc = self.substep(target)
        return qacc
