"""Fixed-Q1 no-contact hybrid dynamics prototype.

This module deliberately excludes contacts, friction, joint-limit constraints,
CCD and warmstart. MuJoCo remains the reference; the NPU path never silently
falls back to CPU.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import torch

from ..contracts import ACTION_SCALE, DECIMATION, DEFAULT_JOINT_POS
from .dynamics import mass_matrix_npu, rnea_npu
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
        solve_device: str = "cpu",
    ) -> None:
        if (model.nq, model.nv) != (Q1_NQ, Q1_NV):
            raise ValueError("NoContactStepper 仅支持固定 Q1 nq=29/nv=28 模型")
        if model.nu < 22:
            raise ValueError("Q1 模型缺少 position actuator")
        if topology.num_bodies != 26:
            raise ValueError("NoContactStepper 仅支持 Q1 26 body 拓扑")
        if solve_device != "cpu":
            raise ValueError("当前 torch_npu 的 linalg.solve 不可用；请显式使用 solve_device='cpu'")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt 必须为有限正数")
        if decimation < 1:
            raise ValueError("decimation 必须 >= 1")
        self.model = model
        self.topology = topology
        self.device = torch.device(device)
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.solve_device = solve_device
        self.cpu_solve_count = 0

        actuator_ids = []
        for name in DEFAULT_JOINT_POS:
            actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if actuator_id < 0:
                raise ValueError(f"Q1 缺少 position actuator: {name}")
            actuator_ids.append(actuator_id)
        actuator_ids = np.asarray(actuator_ids, dtype=np.int64)
        joint_ids = np.asarray(model.actuator_trnid[actuator_ids, 0], dtype=np.int64)
        if np.any(model.actuator_trntype[actuator_ids] != int(mujoco.mjtTrn.mjTRN_JOINT)):
            raise ValueError("NoContactStepper 仅支持 joint position actuator")
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(i)) for i in joint_ids]
        if any(name not in DEFAULT_JOINT_POS for name in names):
            raise ValueError("Q1 actuator 关节缺少默认位置")
        dofs = np.asarray(model.jnt_dofadr[joint_ids], dtype=np.int64)
        if sorted(dofs.tolist()) != list(range(6, 28)):
            raise ValueError("Q1 actuator 必须完整覆盖 22 个 hinge dof")
        self.default_joint = torch.tensor(
            [DEFAULT_JOINT_POS[name] for name in names], dtype=torch.float32, device=self.device
        )
        self.actuator_gain = torch.as_tensor(
            model.actuator_gainprm[actuator_ids, 0], dtype=torch.float32, device=self.device
        )
        self.actuator_bias = torch.as_tensor(
            model.actuator_biasprm[actuator_ids, :3], dtype=torch.float32, device=self.device
        )
        self.force_low = torch.as_tensor(
            model.actuator_forcerange[actuator_ids, 0], dtype=torch.float32, device=self.device
        )
        self.force_high = torch.as_tensor(
            model.actuator_forcerange[actuator_ids, 1], dtype=torch.float32, device=self.device
        )
        self.passive_damping = torch.as_tensor(
            model.dof_damping[dofs], dtype=torch.float32, device=self.device
        )
        self.passive_stiffness = torch.as_tensor(
            model.jnt_stiffness[joint_ids], dtype=torch.float32, device=self.device
        )
        self.springref = torch.as_tensor(
            model.qpos0[model.jnt_qposadr[joint_ids]], dtype=torch.float32, device=self.device
        )
        implicit_damping = np.zeros(Q1_NV, dtype=np.float64)
        implicit_damping[dofs] = -model.actuator_biasprm[actuator_ids, 2] + model.dof_damping[dofs]
        self.implicit_damping = torch.tensor(implicit_damping, dtype=torch.float32, device=self.device)
        self.qpos: torch.Tensor | None = None
        self.qvel: torch.Tensor | None = None
        self.last_qacc: torch.Tensor | None = None

    def _validate_state(self, value: torch.Tensor, name: str, width: int) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} 必须为 tensor")
        if not value.is_npu or value.device != self.device or value.dtype != torch.float32:
            raise ValueError(f"{name} 必须为同设备 float32 NPU tensor")
        if value.ndim != 2 or value.shape[1] != width or value.shape[0] == 0:
            raise ValueError(f"{name} 必须为非空 (N,{width}) tensor")
        if not value.is_contiguous():
            raise ValueError(f"{name} 必须为连续 tensor")
        return value

    def reset(self, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        self.qpos = self._validate_state(qpos, "qpos", Q1_NQ)
        self.qvel = self._validate_state(qvel, "qvel", Q1_NV)
        self.last_qacc = torch.zeros_like(self.qvel)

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
        q = self.qpos[:, 7:]
        qd = self.qvel[:, 6:]
        force = (
            self.actuator_gain * target
            + self.actuator_bias[:, 0]
            + self.actuator_bias[:, 1] * q
            + self.actuator_bias[:, 2] * qd
        )
        force = torch.maximum(torch.minimum(force, self.force_high), self.force_low)
        passive = -self.passive_damping * qd - self.passive_stiffness * (q - self.springref)
        result = torch.zeros_like(self.qvel)
        result[:, 6:] = force + passive
        return result

    def _solve(self, mass: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        self.cpu_solve_count += 1
        return torch.linalg.solve(mass.cpu().double(), rhs.cpu().double()).to(
            device=self.device, dtype=torch.float32
        )

    def substep(self, target: torch.Tensor) -> torch.Tensor:
        self._require_state()
        zero = torch.zeros_like(self.qvel)
        bias = rnea_npu(self.qpos, self.qvel, zero, self.topology)
        mass = mass_matrix_npu(self.qpos, self.topology)
        rhs = self._actuation(target) - bias
        qacc = self._solve(mass, rhs)
        implicit_mass = mass + self.dt * torch.diag_embed(self.implicit_damping)[None]
        implicit_qacc = self._solve(implicit_mass, rhs)
        self.qvel = self.qvel + self.dt * implicit_qacc
        self.qpos = explicit_integrate_positions_npu(self.qpos, self.qvel, self.dt)
        self.last_qacc = qacc
        return qacc

    def control_step(self, action: torch.Tensor) -> torch.Tensor:
        self._require_state()
        if not isinstance(action, torch.Tensor):
            raise TypeError("action 必须为 tensor")
        if action.shape != (self.qpos.shape[0], 22):
            raise ValueError(f"action 必须为 (N,22)，实际 {tuple(action.shape)}")
        if not action.is_npu or action.device != self.device or action.dtype != torch.float32 or not action.is_contiguous():
            raise ValueError("action 必须为同设备连续 float32 NPU tensor")
        target = self.default_joint + ACTION_SCALE * action
        qacc = self.last_qacc
        for _ in range(self.decimation):
            qacc = self.substep(target)
        return qacc
