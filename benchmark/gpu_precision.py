#!/usr/bin/env python3
"""Q1 GPU 精度采集：逐 episode、reset/dynamics、policy/PPO/ONNX 与性能。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

UTC = timezone.utc  # noqa: UP017 - 保持 Python 3.10 兼容

OBS_BLOCKS = {
    "ref_joint_pos": (0, 22),
    "ref_joint_vel": (22, 44),
    "ref_anchor_gravity": (44, 47),
    "projected_gravity": (47, 50),
    "base_ang_vel": (50, 53),
    "joint_pos_rel": (53, 75),
    "joint_vel": (75, 97),
    "last_action": (97, 119),
}
REWARD_NAME_MAP = {
    "motion_global_root_pos": "root_pos",
    "motion_global_root_ori": "root_ori",
    "motion_body_pos": "body_pos",
    "motion_body_ori": "body_ori",
    "motion_body_lin_vel": "body_lin_vel",
    "motion_body_ang_vel": "body_ang_vel",
    "action_rate_l2": "action_rate",
    "joint_limit": "joint_limit",
    "self_collisions": "self_collision",
}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def commit(path: str | Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def dump_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def numpy(value) -> np.ndarray:
    # Warp arrays may alias reusable simulation buffers. Always snapshot now.
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    if hasattr(value, "cpu"):
        return value.cpu().numpy().copy()
    if hasattr(value, "numpy"):
        return value.numpy().copy()
    return np.asarray(value).copy()
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "cpu"):
        return value.cpu().numpy()
    return np.asarray(value)


def metric(a, b) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "max_abs": None}
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0,
        "mean_abs": float(diff.mean()) if diff.size else 0.0,
    }


def setup_stack(repo: Path, bench: Path) -> None:
    os.chdir(repo)
    for p in (repo, repo / "src", bench, bench / "ascend" / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401


def build_official_env(
    repo: Path,
    motion: str,
    device: str,
    num_envs: int,
    seed: int,
    deterministic: bool,
    auto_reset: bool = False,
    large_buffers: bool = True,
):
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.train import TrainConfig

    cfg = TrainConfig.from_task("Q1-Tracking-No-State-Estimation").env
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.auto_reset = auto_reset
    cfg.commands["motion"].motion_file = motion
    if large_buffers:
        cfg.sim.nconmax = 512
        cfg.sim.njmax = 1000
    if deterministic:
        cfg.commands["motion"].joint_position_range = (0.0, 0.0)
        cfg.commands["motion"].pose_range = {}
        cfg.commands["motion"].velocity_range = {}
        cfg.commands["motion"].sampling_mode = "start"
        cfg.events = {}
        for actuator in cfg.scene.entities["robot"].articulation.actuators:
            actuator.delay_min_lag = 0
            actuator.delay_max_lag = 0
        for group in cfg.observations.values():
            for term in group.terms.values():
                term.noise = None
    return ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=None)


def build_native_env(motion: str, seed: int):
    motion_path = Path(motion)
    xml = motion_path.parents[2] / "robots" / "q1_v3" / "xml" / "q1_v3_mc_without_scene.xml"
    if xml.exists():
        os.environ.setdefault("Q1_XML", str(xml))
    os.environ.setdefault("Q1_MOTION", str(motion_path))
    from q1_ascend.envs.tracking_env import Q1TrackingEnv

    env = Q1TrackingEnv(
        nenv=1,
        seed=seed,
        joint_noise=0.0,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
        motion_file=motion,
        auto_reset=False,
    )
    env.reset_all()
    if abs(float(env.model.opt.timestep) - 0.002) > 1e-12:
        raise ValueError(f"native timestep {env.model.opt.timestep} != official 0.002")
    return env


def official_obs(env) -> np.ndarray:
    return numpy(env.observation_manager.compute()["actor"])


def official_reward_terms(env) -> dict[str, np.ndarray]:
    manager = env.reward_manager
    return {
        name: numpy(manager._step_reward[:, i]) / float(manager._term_cfgs[i].weight)
        for i, name in enumerate(manager._term_names)
    }


def model_options(model) -> dict:
    """Serialize options that materially affect trajectory parity."""
    opt = model.opt
    return {
        "timestep": float(opt.timestep), "integrator": int(opt.integrator),
        "solver": int(opt.solver), "iterations": int(opt.iterations),
        "ls_iterations": int(opt.ls_iterations), "tolerance": float(opt.tolerance),
        "ls_tolerance": float(opt.ls_tolerance), "cone": int(opt.cone),
        "jacobian": int(opt.jacobian), "impratio": float(opt.impratio),
        "ccd_iterations": int(opt.ccd_iterations),
        "gravity": numpy(opt.gravity).tolist(), "nq": int(model.nq),
        "nv": int(model.nv), "nu": int(model.nu), "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
    }


def official_state(env) -> dict[str, np.ndarray]:
    data = env.sim.data
    state = {
        "qpos": numpy(data.qpos), "qvel": numpy(data.qvel),
        "qacc": numpy(data.qacc), "xpos": numpy(data.xpos),
        "xquat": numpy(data.xquat), "nefc": numpy(data.nefc),
        "solver_niter": numpy(data.solver_niter),
        "qfrc_actuator": numpy(data.qfrc_actuator),
        "qfrc_constraint": numpy(data.qfrc_constraint),
    }
    try:
        robot = env.scene.entities["robot"].data
        state["robot_xpos"] = numpy(robot.body_link_pos_w)
        state["robot_xquat"] = numpy(robot.body_link_quat_w)
    except (AttributeError, KeyError):
        pass
    try:
        contact = data.contact
        worldid = numpy(contact.struct.worldid).reshape(-1)
        dim = numpy(contact.struct.dim).reshape(-1)
        valid = (dim > 0) & (worldid >= 0)
        state["contact_count"] = np.bincount(worldid[valid], minlength=env.num_envs).astype(np.int32)
        slots = min(int(env.sim.cfg.nconmax), 512)
        valid_indices = np.flatnonzero(valid)
        order = valid_indices[np.argsort(worldid[valid], kind="stable")]
        worldid = worldid[order]
        geom = numpy(contact.struct.geom)
        for field in ("geom1", "geom2", "dist"):
            source = contact.struct.dist if field == "dist" else geom[:, 0 if field == "geom1" else 1]
            values = numpy(source).reshape(-1)[order]
            padded = np.zeros((env.num_envs, slots), dtype=values.dtype)
            for env_id in range(env.num_envs):
                selected = values[worldid == env_id][:slots]
                padded[env_id, : selected.size] = selected
            state["contact_" + field] = padded
        state["contact_slots"] = np.asarray([slots], dtype=np.int32)
    except (AttributeError, KeyError):
        state["contact_count"] = np.full((env.num_envs,), -1, dtype=np.int32)
    return state


def native_state(env) -> dict[str, np.ndarray]:
    d = env.datas[0]
    ids = env.all_body_ids
    return {
        "qpos": d.qpos.copy()[None],
        "qvel": d.qvel.copy()[None],
        "qacc": d.qacc.copy()[None],
        "xpos": d.xpos.copy()[None],
        "xquat": d.xquat.copy()[None],
        "robot_xpos": d.xpos[ids].copy()[None],
        "robot_xquat": d.xquat[ids].copy()[None],
        "contact_count": np.asarray([d.ncon], dtype=np.int32),
        "nefc": np.asarray([d.nefc], dtype=np.int32),
        "solver_niter": np.asarray([d.solver_niter[0]], dtype=np.int32),
        "qfrc_actuator": d.qfrc_actuator.copy()[None],
        "qfrc_constraint": d.qfrc_constraint.copy()[None],
        "contact_geom1": _native_contacts(d.contact.geom1, d.ncon),
        "contact_geom2": _native_contacts(d.contact.geom2, d.ncon),
        "contact_dist": _native_contacts(d.contact.dist, d.ncon),
        "contact_slots": np.asarray([512], dtype=np.int32),
    }


def _native_contacts(values: np.ndarray, count: int) -> np.ndarray:
    result = np.zeros((1, 512), dtype=values.dtype)
    result[0, : min(int(count), 512)] = values[: min(int(count), 512)]
    return result
def stack_state(state: dict[str, np.ndarray], prefix: str = "") -> dict[str, np.ndarray]:
    return {prefix + k: np.concatenate(v, axis=0) for k, v in state.items()}


def compare_states(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    result = {}
    for key in sorted(set(a) & set(b)):
        if key == "contact_count":
            result[key] = {"equal": bool(np.array_equal(a[key], b[key])), "a": a[key].tolist(), "b": b[key].tolist()}
        else:
            result[key] = metric(a[key], b[key])
    return result


def run_reset_parity(repo: Path, motion: str, seed: int, out: Path) -> dict:
    envs = {
        "warp_cuda": build_official_env(repo, motion, "cuda", 1, seed, True),
        "warp_cpu": build_official_env(repo, motion, "cpu", 1, seed, True),
        "native_mujoco": build_native_env(motion, seed),
    }
    try:
        states, obs = {}, {}
        for name, env in envs.items():
            if name == "native_mujoco":
                states[name] = native_state(env)
                obs[name] = env._obs()
            else:
                env.reset()
                states[name] = official_state(env)
                obs[name] = official_obs(env)
        result = {
            "warp_cuda_vs_warp_cpu": {
                "state": compare_states(states["warp_cuda"], states["warp_cpu"]),
                "obs": {k: metric(obs["warp_cuda"][:, s:e], obs["warp_cpu"][:, s:e]) for k, (s, e) in OBS_BLOCKS.items()},
            },
            "warp_cpu_vs_native_mujoco": {
                "state": compare_states(states["warp_cpu"], states["native_mujoco"]),
                "obs": {k: metric(obs["warp_cpu"][:, s:e], obs["native_mujoco"][:, s:e]) for k, (s, e) in OBS_BLOCKS.items()},
            },
        }
        for name in envs:
            np.savez_compressed(out / f"reset_{name}.npz", **states[name], **{f"obs_{k}": obs[name][:, s:e] for k, (s, e) in OBS_BLOCKS.items()})
        return result
    finally:
        for env in envs.values():
            env.close()


class OfficialActorCritic(torch.nn.Module):
    def __init__(self):
        super().__init__()

        def mlp(in_dim, out_dim):
            layers, last = [], in_dim
            for hidden in (512, 256, 128):
                layers += [torch.nn.Linear(last, hidden), torch.nn.ELU()]
                last = hidden
            layers.append(torch.nn.Linear(last, out_dim))
            return torch.nn.Sequential(*layers)

        self.actor = mlp(119, 22)
        self.critic = mlp(251, 1)
        self.log_std = torch.nn.Parameter(torch.zeros(()))

    def forward(self, obs):
        return self.actor(obs), torch.zeros(obs.shape[0], device=obs.device)


def load_official_policy(checkpoint: str, device: str):
    from q1_ascend.runtime.policy import DeterministicPolicy

    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor, critic = raw["actor_state_dict"], raw["critic_state_dict"]
    state = {"log_std": actor["distribution.std_param"]}
    if state["log_std"].numel() > 1:
        # DeterministicPolicy 不使用 log_std；与 ActorCritic 的旧 checkpoint 迁移规则一致。
        state["log_std"] = state["log_std"].mean()
    for key, value in actor.items():
        if key.startswith("mlp."):
            state["actor." + key.removeprefix("mlp.")] = value
    for key, value in critic.items():
        if key.startswith("mlp."):
            state["critic." + key.removeprefix("mlp.")] = value
    net = OfficialActorCritic()
    net.load_state_dict(state)
    policy = DeterministicPolicy(
        net,
        actor["obs_normalizer._mean"],
        actor["obs_normalizer._var"],
        eps=1e-8,
    )
    return policy.to(device).eval()


def make_action_sequence(repo: Path, motion: str, checkpoint: str, seed: int, steps: int, mode: str) -> np.ndarray:
    if mode == "zero":
        return np.zeros((steps, 22), dtype=np.float32)
    if mode == "script":
        t = np.arange(steps, dtype=np.float32)[:, None]
        j = np.arange(22, dtype=np.float32)[None]
        return (0.15 * np.sin(0.07 * t + 0.31 * j) + 0.03 * np.cos(0.13 * t - 0.17 * j)).astype(np.float32)

    env = build_official_env(repo, motion, "cuda", 1, seed, True, auto_reset=True)
    try:
        policy = load_official_policy(checkpoint, "cuda").eval()
        env.reset()
        actions = []
        with torch.no_grad():
            for _ in range(steps):
                obs = torch.as_tensor(official_obs(env), device="cuda")
                action = policy(obs)
                actions.append(action.cpu().numpy()[0])
                env.step(action)
        return np.asarray(actions, dtype=np.float32)
    finally:
        env.close()


def run_dynamics_backend(repo: Path, motion: str, seed: int, backend: str, actions: np.ndarray, out: Path) -> dict[str, np.ndarray]:
    native = backend == "native_mujoco"
    env = build_native_env(motion, seed) if native else build_official_env(
        repo, motion, "cpu" if backend == "warp_cpu" else "cuda", 1, seed, True
    )
    model = env.model if native else env.sim.mj_model
    dump_json(out / f"{backend}_model.json", {
        "backend": backend, "seed": seed, "model_options": model_options(model),
    })
    records: dict[str, list[np.ndarray]] = {}
    frozen_steps = 0
    try:
        if not native:
            env.reset()
        previous = None
        for step in range(actions.shape[0]):
            action = actions[step]
            if native:
                obs_np, reward, done, infos = env.step(action[None])
                state = native_state(env)
                obs = obs_np
                total = reward
                terms = dict(infos["terms"])
                timeout = infos["time_outs"]
            else:
                obs_dict, total, terminated, truncated, _ = env.step(torch.as_tensor(action[None], device=env.device))
                state = official_state(env)
                obs = numpy(obs_dict["actor"])
                terms = {REWARD_NAME_MAP.get(k, k): v for k, v in official_reward_terms(env).items()}
                timeout = numpy(truncated)
                done = numpy(terminated | truncated)
            row = {
                "action": numpy(action)[None], **state, "obs": obs,
                "reward_total": numpy(total), "done": numpy(done),
                "timeout": numpy(timeout),
                **{f"reward_{k}": numpy(v) for k, v in terms.items()},
                **{f"obs_{k}": obs[:, s:e] for k, (s, e) in OBS_BLOCKS.items()},
            }
            for key, value in row.items():
                arr = numpy(value)
                if arr.ndim == 0:
                    arr = arr.reshape(1)
                records.setdefault(key, []).append(arr)
            current = numpy(state["qpos"])
            frozen_steps += int(previous is not None and np.array_equal(current, previous))
            previous = current
            done_ids = np.flatnonzero(numpy(done).reshape(-1))
            if done_ids.size:
                if native:
                    env.reset_done(numpy(done).reshape(-1).astype(bool))
                else:
                    env.reset(env_ids=torch.as_tensor(done_ids, device=env.device))
        data = {k: np.stack(v, axis=0) for k, v in records.items()}
        data["frozen_steps"] = np.asarray([frozen_steps], dtype=np.int32)
        return data
    finally:
        env.close()


def run_dynamics(repo: Path, motion: str, checkpoint: str, seed: int, out: Path, max_steps: int = 500) -> dict:
    summary = {}
    for mode in ("zero", "script", "policy"):
        actions = make_action_sequence(repo, motion, checkpoint, seed, max_steps, mode)
        np.savez_compressed(out / f"{mode}_actions.npz", actions=actions)
        runs = {
            backend: run_dynamics_backend(repo, motion, seed, backend, actions, out)
            for backend in ("warp_cuda", "warp_cpu", "native_mujoco")
        }
        for steps in (20, 100, max_steps):
            if steps > max_steps:
                continue
            for backend, data in runs.items():
                np.savez_compressed(
                    out / f"{mode}_{backend}_{steps}.npz",
                    **{k: v[:steps] for k, v in data.items() if k != "frozen_steps"},
                )
            for group, a_name, b_name in (
                ("warp_cuda_vs_warp_cpu", "warp_cuda", "warp_cpu"),
                ("warp_cpu_vs_native_mujoco", "warp_cpu", "native_mujoco"),
            ):
                a, b = runs[a_name], runs[b_name]
                items = {}
                for key in sorted(set(a) & set(b)):
                    if key in ("done", "timeout", "contact_count", "contact_geom1", "contact_geom2", "contact_slots"):
                        items[key] = {"equal": bool(np.array_equal(a[key][:steps], b[key][:steps]))}
                    else:
                        items[key] = metric(a[key][:steps], b[key][:steps])
                items["frozen_steps"] = {"a": int(a["frozen_steps"][0]), "b": int(b["frozen_steps"][0])}
                summary[f"{group}/{mode}/{steps}"] = items
    return summary

def run_eval(repo: Path, motion: str, checkpoint: str, seed: int, episodes: int, num_envs: int, out: Path) -> dict:
    env = build_official_env(repo, motion, "cuda", num_envs, seed, False, auto_reset=False)
    try:
        policy = load_official_policy(checkpoint, "cuda").eval()
        obs = numpy(env.reset()[0]["actor"])
        obs = torch.as_tensor(obs, device="cuda")
        ep_len = torch.zeros(num_envs, dtype=torch.long, device="cuda")
        metric_names = list(env.command_manager._terms["motion"].metrics)
        metric_sum = {k: torch.zeros(num_envs, device="cuda") for k in metric_names}
        rows = []
        step = 0
        with torch.no_grad():
            while len(rows) < episodes and step < 2000:
                action = policy(obs)
                obs_dict, _, terminated, truncated, _ = env.step(action)
                obs = obs_dict["actor"]
                ep_len += 1
                for name in metric_names:
                    metric_sum[name] += env.command_manager._terms["motion"].metrics[name]
                done = terminated | truncated
                ids = done.nonzero(as_tuple=True)[0]
                if ids.numel():
                    rm, tm = env.reward_manager, env.termination_manager
                    for e in ids.tolist():
                        ret = sum(float(rm._episode_sums[k][e]) for k in rm._episode_sums)
                        count = max(int(ep_len[e]), 1)
                        errors = {k: float(metric_sum[k][e]) / count for k in metric_names}
                        reasons = [k for k, v in tm._term_dones.items() if bool(v[e])]
                        rows.append({
                            "episode": len(rows),
                            "env_id": e,
                            "return": ret,
                            "length": int(ep_len[e]),
                            "terminated": bool(terminated[e]),
                            "timeout": bool(truncated[e]),
                            "termination_reasons": reasons,
                            "tracking_errors": errors,
                        })
                    env.reset(env_ids=ids)
                    obs = env.observation_manager.compute()["actor"]
                    ep_len[ids] = 0
                    for name in metric_names:
                        metric_sum[name][ids] = 0
                step += 1
        rows = rows[:episodes]
        lengths = [r["length"] for r in rows]
        summary = {
            "episodes": len(rows),
            "steps": step,
            "success_rate": sum(r["timeout"] for r in rows) / max(len(rows), 1),
            "episode_length": {
                "mean": statistics.fmean(lengths),
                "std": statistics.pstdev(lengths),
                "min": min(lengths),
                "max": max(lengths),
            },
            "return_mean": statistics.fmean(r["return"] for r in rows),
        }
        dump_json(out / "episodes.json", rows)
        dump_json(out / "summary.json", summary)
        return summary
    finally:
        env.close()


def run_policy_checks(checkpoint: str, seed: int, out: Path) -> dict:
    from q1_ascend.kernels.ppo_ops import gae_torch
    from q1_ascend.runtime.policy import export_policy_onnx
    from q1_ascend.training.ppo import ActorCritic, PPOConfig, ppo_loss

    cpu = load_official_policy(checkpoint, "cpu").eval()
    cuda = load_official_policy(checkpoint, "cuda").eval()
    result = {"batches": {}}
    replay = {"policy": {}, "ppo": {}}
    for batch in (1, 2, 63, 64, 129):
        g = torch.Generator().manual_seed(seed + batch)
        x = torch.randn(batch, 119, generator=g)
        xc = torch.randn(batch, 251, generator=g)
        with torch.no_grad():
            norm_cpu = (x - cpu.normalizer_mean) / torch.sqrt(cpu.normalizer_var + cpu.eps)
            norm_cuda = (x.cuda() - cuda.normalizer_mean) / torch.sqrt(cuda.normalizer_var + cuda.eps)
            a_cpu = cpu.actor_critic.actor(norm_cpu)
            a_cuda = cuda.actor_critic.actor(norm_cuda)
            c_cpu = cpu.actor_critic.critic(xc).squeeze(-1)
            c_cuda = cuda.actor_critic.critic(xc.cuda()).squeeze(-1).cpu()
            act_cpu, act_cuda = cpu(x), cuda(x.cuda()).cpu()
        replay["policy"][str(batch)] = {"actor_obs": x.numpy(), "critic_obs": xc.numpy(), "action_cpu": act_cpu.numpy(), "action_cuda": act_cuda.numpy(), "actor_cpu": a_cpu.numpy(), "critic_cpu": c_cpu.numpy()}
        result["batches"][str(batch)] = {
            "action": metric(act_cpu.numpy(), act_cuda.numpy()),
            "actor": metric(a_cpu.numpy(), a_cuda.cpu().numpy()),
            "critic": metric(c_cpu.numpy(), c_cuda.numpy()),
            "log_std": metric(cpu.actor_critic.log_std.detach().numpy(), cuda.actor_critic.log_std.detach().cpu().numpy()),
        }

    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(256, 119, generator=g)
    actions = torch.randn(256, 22, generator=g)
    old_logp = torch.randn(256, generator=g)
    advantages = torch.randn(256, generator=g)
    returns = torch.randn(256, generator=g)
    old_values = torch.randn(256, generator=g)
    cfg = PPOConfig()
    nets = [ActorCritic(119, 22), ActorCritic(119, 22)]
    nets[1].load_state_dict(nets[0].state_dict())
    updates = []
    for device, net in zip(("cpu", "cuda"), nets):
        net.to(device)
        opt = torch.optim.SGD(net.parameters(), lr=1e-3)
        tensors = [t.to(device) for t in (obs, actions, old_logp, advantages, returns, old_values)]
        loss, metrics = ppo_loss(net, *tensors, cfg)
        opt.zero_grad(); loss.backward()
        grads = {n: p.grad.detach().cpu().numpy().copy() for n, p in net.named_parameters()}
        opt.step()
        updates.append({"loss": float(loss.detach()), "metrics": {k: float(v.detach()) for k, v in metrics.items()}, "grads": grads, "params": {n: p.detach().cpu().numpy().copy() for n, p in net.named_parameters()}})
    replay["ppo"] = {"obs": obs.numpy(), "actions": actions.numpy(), "old_logp": old_logp.numpy(), "advantages": advantages.numpy(), "returns": returns.numpy(), "old_values": old_values.numpy()}
    replay["ppo"].update({f"gradient_{name}": value for name, value in updates[0]["grads"].items()})
    replay["ppo"].update({f"parameter_{name}": value for name, value in updates[0]["params"].items()})
    result["ppo"] = {
        "loss": metric([updates[0]["loss"]], [updates[1]["loss"]]),
        "metrics": {k: metric([updates[0]["metrics"][k]], [updates[1]["metrics"][k]]) for k in updates[0]["metrics"]},
        "gradients": {k: metric(updates[0]["grads"][k], updates[1]["grads"][k]) for k in updates[0]["grads"]},
        "parameters": {k: metric(updates[0]["params"][k], updates[1]["params"][k]) for k in updates[0]["params"]},
    }

    rewards = torch.randn(24, 64, generator=g)
    dones = (torch.rand(24, 64, generator=g) < 0.05).float()
    values = torch.randn(24, 64, generator=g)
    last = torch.randn(64, generator=g)
    adv_cpu, ret_cpu = gae_torch(rewards, dones, values, last, 0.99, 0.95)
    adv_cuda, ret_cuda = gae_torch(rewards.cuda(), dones.cuda(), values.cuda(), last.cuda(), 0.99, 0.95)
    result["gae"] = {"advantages": metric(adv_cpu.numpy(), adv_cuda.cpu().numpy()), "returns": metric(ret_cpu.numpy(), ret_cuda.cpu().numpy())}

    onnx_path = export_policy_onnx(cpu, out / "policy.onnx")
    import onnxruntime as ort
    providers = ort.get_available_providers()
    x = torch.randn(64, 119, generator=g).numpy()
    ref_cpu = cpu(torch.from_numpy(x)).detach().numpy()
    ref_cuda = cuda(torch.from_numpy(x).cuda()).cpu().detach().numpy()
    result["onnx"] = {"path": str(onnx_path), "providers": providers, "torch_cpu_vs_cuda": metric(ref_cpu, ref_cuda)}
    for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        if provider not in providers:
            continue
        options = [{"use_tf32": 0}] if provider == "CUDAExecutionProvider" else [{}]
        sess = ort.InferenceSession(
            str(onnx_path), providers=[provider], provider_options=options,
        )
        y = sess.run(None, {"obs": x})[0]
        result["onnx"][provider] = metric(ref_cpu, y)

    saved = out / "roundtrip.pt"
    torch.save({"model": cpu.state_dict()}, saved)
    loaded = load_official_policy(checkpoint, "cpu").eval()
    loaded.load_state_dict(torch.load(saved, map_location="cpu", weights_only=False)["model"])
    result["checkpoint_roundtrip"] = metric(cpu(torch.from_numpy(x)).detach().numpy(), loaded(torch.from_numpy(x)).detach().numpy())
    replay["onnx"] = {"input": x, "torch_cpu": ref_cpu, "torch_cuda": ref_cuda}
    for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
        if provider in providers:
            options = [{"use_tf32": 0}] if provider == "CUDAExecutionProvider" else [{}]
            session = ort.InferenceSession(str(onnx_path), providers=[provider], provider_options=options)
            replay["onnx"]["onnx_" + provider] = session.run(None, {"obs": x})[0]
    replay["checkpoint_roundtrip"] = {"model": cpu.state_dict()}
    flat = {}
    for group, values in replay.items():
        if group == "checkpoint_roundtrip":
            continue
        for name, value in values.items():
            if isinstance(value, dict):
                flat.update({f"{group}_{name}_{field}": array for field, array in value.items()})
            else:
                flat[f"{group}_{name}"] = value
    np.savez_compressed(out / "replay_tensors.npz", **flat)
    return result


def timed_cuda(fn, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(runs):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); fn(); end.record(); end.synchronize()
        values.append(start.elapsed_time(end))
    return {"median_ms": statistics.median(values), "p95_ms": sorted(values)[min(len(values)-1, int(0.95*len(values)))], "runs_ms": values}


def run_perf(repo: Path, motion: str, checkpoint: str, out: Path) -> dict:
    policy = load_official_policy(checkpoint, "cuda").eval()
    result = {"policy": {}, "env": {}, "full_ppo": {}}
    for batch in (1, 64, 256):
        x = torch.randn(batch, 119, device="cuda")
        with torch.no_grad():
            result["policy"][str(batch)] = timed_cuda(lambda x=x: policy(x), 5, 10)
    for num_envs in (64, 256, 1024, 4096):
        env = build_official_env(repo, motion, "cuda", num_envs, 42, True, auto_reset=True, large_buffers=False)
        try:
            env.reset()
            action = torch.zeros(num_envs, 22, device="cuda")
            timing = timed_cuda(lambda env=env, action=action: [env.step(action) for _ in range(24)], 5, 10)
            timing["env_steps_per_s"] = num_envs * 24 * 1000 / timing["median_ms"]
            timing["max_memory_mib"] = torch.cuda.max_memory_allocated() / (1024**2)
            result["env"][str(num_envs)] = timing
        finally:
            env.close()
            torch.cuda.empty_cache()
    cmd = [sys.executable, "scripts/train.py", "Q1-Tracking-No-State-Estimation", "--motion-file", motion,
           "--env.scene.num-envs", "2304", "--agent.max-iterations", "1", "--agent.logger", "tensorboard",
           "--agent.run-name", "gpu_precision_perf"]
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    (out / "full_ppo_2304x24.log").write_text(proc.stdout)
    wall_s = time.perf_counter() - start
    iteration_match = re.search(r"Iteration time:\s*([0-9.]+)s", proc.stdout)
    collection_match = re.search(r"Collection time:\s*([0-9.]+)s", proc.stdout)
    learning_match = re.search(r"Learning time:\s*([0-9.]+)s", proc.stdout)
    iteration_s = float(iteration_match.group(1)) if iteration_match else None
    result["full_ppo"] = {
        "command": cmd,
        "returncode": proc.returncode,
        "wall_s": wall_s,
        "iteration_s": iteration_s,
        "collection_s": float(collection_match.group(1)) if collection_match else None,
        "learning_s": float(learning_match.group(1)) if learning_match else None,
        "env_steps": 2304 * 24,
        "iteration_env_steps_per_s": (2304 * 24 / iteration_s) if iteration_s else None,
    }
    return result


def manifest(args: argparse.Namespace, started: str) -> dict:
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,memory.used",
        "--format=csv,noheader", "--id=0"
    ], text=True).strip()
    import importlib.metadata as md
    packages = {}
    for name in ("torch", "mujoco", "mujoco-warp", "warp-lang", "onnx", "onnxruntime-gpu", "q1-ascend", "mjlab"):
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = None
    return {
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "gpu": gpu,
        "cuda_toolkit": torch.version.cuda,
        "packages": packages,
        "commits": {"mjlab": commit(Path(args.repo).parent / "mjlab"), "primebot_rl_mjlab": commit(args.repo), "q1-task-bench": commit(args.bench)},
        "code_sha256": {"gpu_precision.py": sha256(Path(__file__)), "compare_precision_npz.py": sha256(Path(__file__).with_name("compare_precision_npz.py")), "verify_precision_npz.py": sha256(Path(__file__).with_name("verify_precision_npz.py"))},
        "source_roots": {"repo": str(Path(args.repo).resolve()), "bench": str(Path(args.bench).resolve())},
        "sha256": {"motion": sha256(args.motion), "checkpoint": sha256(args.checkpoint)},
        "command": [sys.executable, *sys.argv],
        "config": {"seed": args.seed, "episodes": args.episodes, "num_envs": args.num_envs, "dynamics_seeds": args.dynamics_seeds},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    p.add_argument("--bench", default="/root/autodl-tmp/q1-task-bench")
    p.add_argument("--motion", default="/root/autodl-tmp/q1-stack/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz")
    p.add_argument("--checkpoint", default="/root/autodl-tmp/q1-stack/primebot_rl_mjlab/logs/rsl_rl/q1_tracking/2026-12-24_11-43-55_q1_install_smoke/model_0.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=101)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--skip-dynamics", action="store_true")
    p.add_argument("--dynamics-seeds", type=int, nargs="+", default=[42], help="动态对账 seed；主 seed 始终执行")
    p.add_argument("--skip-policy", action="store_true")
    p.add_argument("--skip-perf", action="store_true")
    args = p.parse_args()
    args.repo, args.bench = Path(args.repo), Path(args.bench)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("eval", "dynamics", "policy", "perf", "logs"):
        (args.output / name).mkdir(exist_ok=True)
    started = datetime.now(UTC).isoformat()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    setup_stack(args.repo, args.bench)
    result = {"manifest": manifest(args, started)}
    print("[1/5] eval", flush=True)
    result["eval"] = run_eval(args.repo, args.motion, args.checkpoint, args.seed, args.episodes, args.num_envs, args.output / "eval")
    print("[2/5] reset", flush=True)
    result["reset"] = run_reset_parity(args.repo, args.motion, args.seed, args.output / "dynamics")
    if not args.skip_dynamics:
        print("[3/5] dynamics", flush=True)
        dynamics = {}
        for dynamics_seed in dict.fromkeys([args.seed, *args.dynamics_seeds]):
            print(f"[3/5] dynamics seed={dynamics_seed}", flush=True)
            seed_out = args.output / "dynamics" / f"seed_{dynamics_seed}"
            seed_out.mkdir(parents=True, exist_ok=True)
            dynamics[str(dynamics_seed)] = run_dynamics(args.repo, args.motion, args.checkpoint, dynamics_seed, seed_out)
        result["dynamics"] = dynamics
    if not args.skip_policy:
        print("[4/5] policy", flush=True)
        result["policy"] = run_policy_checks(args.checkpoint, args.seed, args.output / "policy")
    if not args.skip_perf:
        print("[5/5] perf", flush=True)
        result["perf"] = run_perf(args.repo, args.motion, args.checkpoint, args.output / "perf")
    result["manifest"]["finished_utc"] = datetime.now(UTC).isoformat()
    dump_json(args.output / "manifest.json", result)
    print(json.dumps(result["manifest"], indent=2, ensure_ascii=False))
    print(f"DONE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
