"""官方 mjlab/mujoco_warp 后端适配器。

该后端保留官方环境、奖励、终止、观测与域随机化语义；策略设备可以是 NPU，
物理设备可以是 CPU（Warp CPU）或 CUDA（Warp CUDA）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


class MjlabVecEnv:
    def __init__(
        self,
        num_envs: int,
        device: str = "cpu",
        motion_file: str | None = None,
        seed: int = 0,
        start_mode: str = "adaptive",
        obs_noise: bool = True,
        act_delay_max: int = 10,
        official_stack: str | None = None,
        task_id: str = "Q1-Tracking-No-State-Estimation",
        disable_events: bool = False,
    ):
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("num_envs 必须为正整数")
        official_stack = official_stack or os.environ.get(
            "Q1_OFFICIAL_STACK", "/workspace/q1/repos/primebot_rl_mjlab"
        )
        stack = Path(official_stack).resolve()
        mjlab_src = stack.parent / "mjlab" / "src"
        for path in (str(stack), str(mjlab_src), str(stack / "src")):
            if path not in sys.path:
                sys.path.insert(0, path)

        import mjlab
        import src.tasks  # noqa: F401
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_env_cfg

        mjlab_file = Path(mjlab.__file__).resolve()
        if mjlab_src.resolve() not in mjlab_file.parents:
            raise RuntimeError(f"mjlab 解析到非预期路径: {mjlab_file}")

        motion_file = motion_file or os.environ.get("Q1_MOTION")
        if not motion_file or not Path(motion_file).is_file():
            raise FileNotFoundError("mjlab 后端需要有效的 --motion-file 或 Q1_MOTION")

        cfg = load_env_cfg(task_id)
        cfg.scene.num_envs = num_envs
        cfg.commands["motion"].motion_file = str(motion_file)
        cfg.sim.nconmax = max(512, cfg.sim.nconmax)
        cfg.sim.njmax = max(1000, cfg.sim.njmax)
        if disable_events:
            cfg.events = {}

        motion_cmd = cfg.commands["motion"]
        if start_mode == "start":
            motion_cmd.sampling_mode = "start"
            motion_cmd.pose_range = {}
            motion_cmd.velocity_range = {}
            motion_cmd.joint_position_range = (0.0, 0.0)
        elif start_mode == "uniform":
            motion_cmd.sampling_mode = "uniform"
        else:
            motion_cmd.sampling_mode = "adaptive"

        if not obs_noise:
            for group in cfg.observations.values():
                for term in group.terms.values():
                    term.noise = None
        for actuator in cfg.scene.entities["robot"].articulation.actuators:
            actuator.delay_min_lag = 0
            actuator.delay_max_lag = int(act_delay_max)

        import torch

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("请求 Warp CUDA，但未检测到可用 NVIDIA GPU")
        self.device = device
        self.num_envs = num_envs
        self.num_actions = 22
        self.boundary_metrics = {"host_transfers": 0, "host_bytes": 0, "syncs": 0}
        self._raw = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)
        self._raw.seed(seed)
        self.env = RslRlVecEnvWrapper(self._raw, clip_actions=None)

    def _to_numpy(self, value):
        import torch

        tensor = torch.as_tensor(value)
        self.boundary_metrics["host_transfers"] += 1
        self.boundary_metrics["host_bytes"] += tensor.numel() * tensor.element_size()
        self.boundary_metrics["syncs"] += 1
        return tensor.detach().cpu().numpy()

    def reset_tensor(self):
        obs, _ = self.env.reset()
        return obs["actor"]

    def reset(self) -> np.ndarray:
        return self._to_numpy(self.reset_tensor()).astype(np.float32, copy=False)

    def step_tensor(self, actions: np.ndarray | torch.Tensor):
        import torch

        action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        obs, rewards, dones, extras = self.env.step(action_tensor)
        reward_manager = self._raw.reward_manager
        terms = {}
        for index, name in enumerate(reward_manager._term_names):
            weight = float(reward_manager._term_cfgs[index].weight)
            value = reward_manager._step_reward[:, index].mean()
            terms[name] = value / weight if weight else value
        time_outs = extras.get("time_outs")
        if time_outs is None:
            time_outs = torch.zeros_like(dones, dtype=torch.bool)
        return obs["actor"], rewards, dones, {"terms": terms, "time_outs": time_outs}

    def step(self, actions: np.ndarray):
        obs, rewards, dones, info = self.step_tensor(actions)
        return (
            self._to_numpy(obs).astype(np.float32, copy=False),
            self._to_numpy(rewards).astype(np.float64, copy=False),
            self._to_numpy(dones).astype(bool),
            {
                "terms": {name: float(self._to_numpy(value)) for name, value in info["terms"].items()},
                "time_outs": self._to_numpy(info["time_outs"]).astype(bool),
            },
        )

    def quality_metrics(self, ids: np.ndarray | None = None) -> dict[str, np.ndarray]:
        import torch
        from src.tasks.tracking.mdp.metrics import (
            compute_ee_orientation_error,
            compute_ee_position_error,
            compute_joint_velocity_error,
            compute_mpkpe,
            compute_root_relative_mpkpe,
        )

        command = self._raw.command_manager.get_term("motion")
        ee_names = tuple(self._raw.cfg.terminations["ee_body_pos"].params["body_names"])
        values = {
            "mpkpe": compute_mpkpe(command),
            "r_mpkpe": compute_root_relative_mpkpe(command),
            "ee_pos_error": compute_ee_position_error(command, ee_names),
            "ee_ori_error": compute_ee_orientation_error(command, ee_names),
            "joint_vel_error": compute_joint_velocity_error(command),
        }
        if ids is not None:
            index = torch.as_tensor(ids, device=command.anchor_pos_w.device)
            values = {name: value[index] for name, value in values.items()}
        return {name: value.detach().cpu().numpy() for name, value in values.items()}

    def close(self) -> None:
        self.env.close()
