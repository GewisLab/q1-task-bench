"""Shared fixed-Q1 actuator specification and force computation."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import torch

from ..contracts import ACTION_SCALE, DEFAULT_JOINT_POS
from .topology import Q1_NV


class Q1Actuator:
    """Position servo, passive joint force and implicit damping rules."""

    def __init__(self, model: Any, action_scale: float = ACTION_SCALE) -> None:
        self.model = model
        self.action_scale = float(action_scale)
        self.actuator_ids = np.asarray(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in DEFAULT_JOINT_POS],
            dtype=np.int64,
        )
        if np.any(self.actuator_ids < 0):
            raise ValueError("Q1 position actuator 不完整")
        joint_ids = np.asarray(model.actuator_trnid[self.actuator_ids, 0], dtype=np.int64)
        if np.any(model.actuator_trntype[self.actuator_ids] != int(mujoco.mjtTrn.mjTRN_JOINT)):
            raise ValueError("Q1Actuator 仅支持 joint position actuator")
        self.joint_ids = joint_ids
        self.dofs = np.asarray(model.jnt_dofadr[joint_ids], dtype=np.int64)
        if sorted(self.dofs.tolist()) != list(range(6, 28)):
            raise ValueError("Q1 actuator 必须完整覆盖 22 个 hinge dof")
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(i)) for i in joint_ids]
        self.default_joint = np.asarray([DEFAULT_JOINT_POS[name] for name in names], dtype=np.float64)
        self.gain = np.asarray(model.actuator_gainprm[self.actuator_ids, 0], dtype=np.float64)
        self.bias = np.asarray(model.actuator_biasprm[self.actuator_ids, :3], dtype=np.float64)
        self.force_low = np.asarray(model.actuator_forcerange[self.actuator_ids, 0], dtype=np.float64)
        self.force_high = np.asarray(model.actuator_forcerange[self.actuator_ids, 1], dtype=np.float64)
        self.passive_damping = np.asarray(model.dof_damping[self.dofs], dtype=np.float64)
        self.passive_stiffness = np.asarray(model.jnt_stiffness[joint_ids], dtype=np.float64)
        self.springref = np.asarray(model.qpos0[model.jnt_qposadr[joint_ids]], dtype=np.float64)
        self.base_damping = np.asarray(model.dof_damping, dtype=np.float64).copy()
        self.actuator_damping = -self.bias[:, 2]
        self._torch_cache: dict[torch.device, dict[str, torch.Tensor]] = {}

    def target_numpy(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (22,) or not np.isfinite(action).all():
            raise ValueError("action 必须为有限 (22,) 数组")
        return self.default_joint + self.action_scale * action

    def target_torch(self, action: torch.Tensor, device: str | torch.device) -> torch.Tensor:
        if not isinstance(action, torch.Tensor):
            raise TypeError("action 必须为 tensor")
        if action.shape[-1:] != (22,):
            raise ValueError("action 最后一维必须为 22")
        return self.default_joint_torch(device) + self.action_scale * action

    def default_joint_torch(self, device: str | torch.device) -> torch.Tensor:
        return self._torch_parameters(device)["default_joint"]

    def _torch_parameters(self, device: str | torch.device) -> dict[str, torch.Tensor]:
        device = torch.device(device)
        if device not in self._torch_cache:
            self._torch_cache[device] = {
                name: torch.as_tensor(value, dtype=torch.float32, device=device)
                for name, value in (
                    ("default_joint", self.default_joint),
                    ("gain", self.gain),
                    ("bias", self.bias),
                    ("force_low", self.force_low),
                    ("force_high", self.force_high),
                    ("passive_damping", self.passive_damping),
                    ("passive_stiffness", self.passive_stiffness),
                    ("springref", self.springref),
                    ("base_damping", self.base_damping),
                    ("actuator_damping", self.actuator_damping),
                )
            }
        return self._torch_cache[device]

    def force_numpy(self, qpos: np.ndarray, qvel: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        qpos = np.asarray(qpos, dtype=np.float64)
        qvel = np.asarray(qvel, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if qpos.shape != (29,) or qvel.shape != (28,) or target.shape != (22,):
            raise ValueError("qpos/qvel/target 形状必须为 (29,)/(28,)/(22,)")
        q = qpos[7:]
        qd = qvel[6:]
        force = self.gain * target + self.bias[:, 0] + self.bias[:, 1] * q + self.bias[:, 2] * qd
        force = np.clip(force, self.force_low, self.force_high)
        saturated = (force <= self.force_low) | (force >= self.force_high)
        passive = -self.passive_damping * qd - self.passive_stiffness * (q - self.springref)
        result = np.zeros(Q1_NV, dtype=np.float64)
        result[6:] = force + passive
        return result, saturated

    def force_torch(
        self, qpos: torch.Tensor, qvel: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if qpos.ndim != 2 or qpos.shape[1] != 29 or qvel.shape != (qpos.shape[0], 28) or target.shape != (qpos.shape[0], 22):
            raise ValueError("qpos/qvel/target 必须为 (N,29)/(N,28)/(N,22)")
        parameters = self._torch_parameters(qpos.device)
        q = qpos[:, 7:]
        qd = qvel[:, 6:]
        force = (
            parameters["gain"] * target
            + parameters["bias"][:, 0]
            + parameters["bias"][:, 1] * q
            + parameters["bias"][:, 2] * qd
        )
        force = torch.maximum(torch.minimum(force, parameters["force_high"]), parameters["force_low"])
        saturated = (force <= parameters["force_low"]) | (force >= parameters["force_high"])
        passive = -parameters["passive_damping"] * qd - parameters["passive_stiffness"] * (q - parameters["springref"])
        result = torch.zeros_like(qvel)
        result[:, 6:] = force + passive
        return result, saturated

    def implicit_damping_numpy(self, saturated: np.ndarray) -> np.ndarray:
        damping = self.base_damping.copy()
        damping[self.dofs] += np.where(saturated, 0.0, self.actuator_damping)
        return damping

    def implicit_damping_torch(self, saturated: torch.Tensor, device: str | torch.device) -> torch.Tensor:
        parameters = self._torch_parameters(device)
        actuator = torch.where(saturated, torch.zeros_like(parameters["actuator_damping"]), parameters["actuator_damping"])
        return torch.cat((parameters["base_damping"][:6].expand(saturated.shape[0], -1), parameters["base_damping"][6:].expand(saturated.shape[0], -1) + actuator), dim=1)
