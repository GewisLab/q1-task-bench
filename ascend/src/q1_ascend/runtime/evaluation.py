"""Q1 native 策略评估与 sim2sim 的共享实现。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..contracts import BODY_NAMES, CONTROL_DT, EE_BODIES, EPISODE_S
from ..envs.tracking_env import Q1TrackingEnv, quat_error_magnitude
from .policy import DeterministicPolicy


@dataclass
class EvaluationResult:
    summary: dict[str, float]
    episodes: list[dict[str, float]]
    environment: dict[str, Any]
    trajectory: np.ndarray | None = None


def _quality_metrics(env: Q1TrackingEnv, i: int) -> dict[str, float]:
    data = env.datas[i]
    ref = env.reference_at(i)
    st = env._robot_state(data, i)
    body_pos_rel, body_quat_rel = env.relative_reference(i, st, ref)
    idx = env.cmd_body_idx
    anchor_i = env.body_index[env.anchor_id]
    robot_pos = st["body_pos"][idx]
    robot_quat = st["body_quat"][idx]
    ref_pos = ref["body_pos"][idx]
    ee_indices = [BODY_NAMES.index(name) for name in EE_BODIES]

    mpkpe = np.linalg.norm(body_pos_rel - robot_pos, axis=-1).mean()
    ref_relative = ref_pos - ref["body_pos"][anchor_i]
    robot_relative = robot_pos - st["anchor_pos"]
    r_mpkpe = np.linalg.norm(ref_relative - robot_relative, axis=-1).mean()
    ee_pos = np.linalg.norm(
        body_pos_rel[ee_indices] - robot_pos[ee_indices], axis=-1
    ).mean()
    ee_dots = np.abs(np.sum(body_quat_rel[ee_indices] * robot_quat[ee_indices], axis=-1))
    ee_ori = np.mean(2.0 * np.arccos(np.clip(ee_dots, 0.0, 1.0)))
    joint_vel = np.linalg.norm(ref["joint_vel"] - data.qvel[6:6 + env.nu])
    return {
        "mpkpe": float(mpkpe),
        "r_mpkpe": float(r_mpkpe),
        "ee_pos_error": float(ee_pos),
        "ee_ori_error": float(ee_ori),
        "joint_vel_error": float(joint_vel),
    }


def _evaluate_mjlab(
    checkpoint: str | Path,
    motion_file: str | None,
    episodes: int,
    device: str,
    stochastic: bool,
    max_steps: int | None,
    sim_device: str,
    official_stack: str,
    graph_mode: str,
) -> EvaluationResult:
    from mjlab.utils.lab_api.math import quat_error_magnitude

    from ..envs.mjlab_env import MjlabVecEnv

    policy = DeterministicPolicy.from_checkpoint(checkpoint, device=device)
    if graph_mode == "torchair":
        from .policy import compile_policy_npu

        policy = compile_policy_npu(policy)
    env = MjlabVecEnv(
        num_envs=episodes,
        device=sim_device,
        motion_file=motion_file,
        seed=0,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
        official_stack=official_stack,
    )
    obs = env.reset()
    active = np.ones(episodes, dtype=bool)
    returns = np.zeros(episodes, dtype=np.float64)
    lengths = np.zeros(episodes, dtype=np.int64)
    quality: list[dict[str, list[float]]] = [
        {name: [] for name in ("mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error")}
        for _ in range(episodes)
    ]
    anchor_pos: list[list[float]] = [[] for _ in range(episodes)]
    anchor_ori: list[list[float]] = [[] for _ in range(episodes)]
    limit = max_steps or int(EPISODE_S / CONTROL_DT) + 1
    try:
        for _ in range(limit):
            ids = np.nonzero(active)[0]
            if ids.size == 0:
                break
            obs_t = torch.as_tensor(obs[ids], device=device, dtype=torch.float32)
            with torch.inference_mode():
                action = policy(obs_t)
                if stochastic:
                    std = policy.actor_critic.log_std.exp().expand_as(action)
                    action = action + std * torch.randn_like(action)
            if policy.action_clip is not None:
                action = action.clamp(-policy.action_clip, policy.action_clip)
            full_action = np.zeros((episodes, env.num_actions), dtype=np.float32)
            full_action[ids] = action.cpu().numpy()
            obs, rewards, dones, _ = env.step(full_action)
            returns[ids] += rewards[ids]
            lengths[ids] += 1

            command = env._raw.command_manager.get_term("motion")
            pos = (command.anchor_pos_w - command.robot_anchor_pos_w).norm(dim=-1).cpu().numpy()
            ori = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w).cpu().numpy()
            metrics = env.quality_metrics(ids)
            for i in ids:
                anchor_pos[int(i)].append(float(pos[i]))
                anchor_ori[int(i)].append(float(ori[i]))
                for name, values in metrics.items():
                    quality[int(i)][name].append(float(values[np.nonzero(ids == i)[0][0]]))
            active[ids[dones[ids]]] = False
    finally:
        env.close()

    results = []
    for i in range(episodes):
        result = {
            "episode": i,
            "return": float(returns[i]),
            "steps": int(lengths[i]),
            "mean_anchor_pos_err": float(np.mean(anchor_pos[i])) if anchor_pos[i] else float("nan"),
            "mean_anchor_ori_err": float(np.mean(anchor_ori[i])) if anchor_ori[i] else float("nan"),
        }
        for name, values in quality[i].items():
            result[name] = float(np.mean(values)) if values else float("nan")
        results.append(result)
    summary = {
        "mean_return": float(np.mean([e["return"] for e in results])),
        "mean_steps": float(np.mean([e["steps"] for e in results])),
        "success_rate": float(np.mean([e["steps"] >= int(EPISODE_S / CONTROL_DT) for e in results])),
        "mean_anchor_pos_err": float(np.nanmean([e["mean_anchor_pos_err"] for e in results])),
        "mean_anchor_ori_err": float(np.nanmean([e["mean_anchor_ori_err"] for e in results])),
        "stochastic": float(stochastic),
    }
    for name in ("mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error"):
        summary[name] = float(np.nanmean([e[name] for e in results]))
    return EvaluationResult(summary, results, {"device": device, "sim_device": sim_device}, None)


def evaluate_policy(
    checkpoint: str | Path,
    motion_file: str | None = None,
    episodes: int = 1,
    device: str = "cpu",
    stochastic: bool = False,
    max_steps: int | None = None,
    record_trajectory: bool = False,
    backend: str = "native",
    sim_device: str = "cpu",
    official_stack: str | None = None,
    graph_mode: str = "eager",
) -> EvaluationResult:
    if backend == "mjlab":
        return _evaluate_mjlab(
            checkpoint, motion_file, episodes, device, stochastic, max_steps,
            sim_device, official_stack, graph_mode,
        )
    if backend != "native":
        raise ValueError(f"未知评估 backend: {backend}")
    if episodes < 1:
        raise ValueError("episodes 必须 >= 1")
    policy = DeterministicPolicy.from_checkpoint(checkpoint, device=device)
    if graph_mode == "torchair":
        from .policy import compile_policy_npu

        policy = compile_policy_npu(policy)
    env = Q1TrackingEnv(
        nenv=episodes,
        seed=0,
        joint_noise=0.0,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
        motion_file=motion_file,
        auto_reset=False,
    )

    obs = env._obs()
    active = np.ones(episodes, dtype=bool)
    returns = np.zeros(episodes, dtype=np.float64)
    lengths = np.zeros(episodes, dtype=np.int64)
    pos_errors: list[list[float]] = [[] for _ in range(episodes)]
    ori_errors: list[list[float]] = [[] for _ in range(episodes)]
    quality: list[dict[str, list[float]]] = [
        {name: [] for name in ("mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error")}
        for _ in range(episodes)
    ]
    trajectories: list[np.ndarray] = []
    limit = max_steps or int(EPISODE_S / CONTROL_DT) + 1

    try:
        for _ in range(limit):
            ids = np.nonzero(active)[0]
            if ids.size == 0:
                break
            obs_t = torch.as_tensor(obs[ids], device=device, dtype=torch.float32)
            with torch.inference_mode():
                action = policy(obs_t)
                if stochastic:
                    std = policy.actor_critic.log_std.exp().expand_as(action)
                    action = action + std * torch.randn_like(action)
            action = action if policy.action_clip is None else action.clamp(
                -policy.action_clip, policy.action_clip
            )
            action = action.cpu().numpy().astype(np.float32)

            full_action = np.zeros((episodes, env.nu), dtype=np.float32)
            full_action[ids] = action
            obs, rewards, dones, _ = env.step(full_action, active_mask=active)
            returns[ids] += rewards[ids]
            lengths[ids] += 1

            for i in ids:
                data = env.datas[int(i)]
                ref = env.reference_at(int(i))
                anchor_i = env.body_index[env.anchor_id]
                pos_errors[int(i)].append(
                    float(np.linalg.norm(data.xpos[anchor_i] - ref["body_pos"][anchor_i]))
                )
                ori_errors[int(i)].append(
                    float(quat_error_magnitude(data.xquat[anchor_i], ref["body_quat"][anchor_i]))
                )
                for name, value in _quality_metrics(env, int(i)).items():
                    quality[int(i)][name].append(value)
                if record_trajectory:
                    trajectories.append(data.qpos.copy())

            finished = ids[dones[ids]]
            active[finished] = False
    finally:
        env.close()

    episode_results = []
    for i in range(episodes):
        result = {
            "episode": i,
            "return": float(returns[i]),
            "steps": int(lengths[i]),
            "mean_anchor_pos_err": float(np.mean(pos_errors[i])) if pos_errors[i] else float("nan"),
            "mean_anchor_ori_err": float(np.mean(ori_errors[i])) if ori_errors[i] else float("nan"),
        }
        for name, values in quality[i].items():
            result[name] = float(np.mean(values)) if values else float("nan")
        episode_results.append(result)

    summary = {
        "mean_return": float(np.mean([e["return"] for e in episode_results])),
        "mean_steps": float(np.mean([e["steps"] for e in episode_results])),
        "success_rate": float(np.mean([e["steps"] >= int(EPISODE_S / CONTROL_DT) for e in episode_results])),
        "mean_anchor_pos_err": float(np.nanmean([e["mean_anchor_pos_err"] for e in episode_results])),
        "mean_anchor_ori_err": float(np.nanmean([e["mean_anchor_ori_err"] for e in episode_results])),
        "stochastic": float(stochastic),
    }
    for name in ("mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error"):
        summary[name] = float(np.nanmean([e[name] for e in episode_results]))
    trajectory = np.stack(trajectories) if trajectories else None
    return EvaluationResult(summary, episode_results, {"device": device}, trajectory)
