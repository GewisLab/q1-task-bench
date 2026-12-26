"""官方 mjlab 与 native MuJoCo 的逐项精度对账。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np
import torch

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


def build_mjlab_env(num_envs: int = 1, motion_file: str | None = None):
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Q1-Tracking-No-State-Estimation")
    cfg.scene.num_envs = num_envs
    if motion_file:
        cfg.commands["motion"].motion_file = motion_file
    cfg.commands["motion"].joint_position_range = (0.0, 0.0)
    cfg.commands["motion"].pose_range = {}
    cfg.commands["motion"].velocity_range = {}
    cfg.commands["motion"].sampling_mode = "start"
    cfg.sim.nconmax = 512
    cfg.sim.njmax = 1000
    cfg.events = {}
    for actuator in cfg.scene.entities["robot"].articulation.actuators:
        actuator.delay_min_lag = 0
        actuator.delay_max_lag = 0
    for group in cfg.observations.values():
        for term in group.terms.values():
            term.noise = None
    return ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)


def _actor_obs(obs):
    if isinstance(obs, dict):
        obs = obs["actor"]
    return obs.detach().cpu().numpy()


def _official_terms(env) -> dict[str, np.ndarray]:
    manager = env.reward_manager
    result = {}
    for index, name in enumerate(manager._term_names):
        weight = float(manager._term_cfgs[index].weight)
        result[name] = manager._step_reward[:, index].detach().cpu().numpy() / weight
    return result


def _metric(official: np.ndarray, native: np.ndarray, atol: float, rel_tol: float) -> dict[str, float]:
    diff = np.abs(official - native)
    denom = np.maximum(np.abs(official), 1e-12)
    scaled = diff / (atol + rel_tol * np.abs(official))
    failed_mask = scaled > 1.0
    failed = np.argwhere(failed_mask)
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0,
        "max_rel": float((diff / denom).max()) if diff.size else 0.0,
        "max_scaled_error": float(scaled.max()) if scaled.size else 0.0,
        "failed_count": int(np.count_nonzero(failed_mask)),
        "first_failed_index": failed[0].tolist() if failed.size else None,
    }


def run_parity(
    motion_file: str,
    steps: int = 20,
    obs_atol: float = 1e-5,
    reward_atol: float = 1e-5,
    state_atol: float = 1e-5,
    term_atol: float = 1e-5,
    rel_tol: float = 0.01,
    backend: str = "mjlab",
) -> dict:
    from q1_ascend.envs.tracking_env import Q1TrackingEnv

    official = build_mjlab_env(1, motion_file)
    official.seed(0)
    if backend == "mjlab":
        from q1_ascend.envs.mjlab_env import MjlabVecEnv

        native = MjlabVecEnv(
            num_envs=1,
            device="cpu",
            motion_file=motion_file,
            seed=0,
            start_mode="start",
            obs_noise=False,
            act_delay_max=0,
            disable_events=True,
        )
    elif backend == "native":
        native = Q1TrackingEnv(
            nenv=1,
            joint_noise=0.0,
            start_mode="start",
            obs_noise=False,
            act_delay_max=0,
            motion_file=motion_file,
            auto_reset=False,
        )
    else:
        raise ValueError("backend 必须为 mjlab 或 native")
    records = []
    items: dict[str, dict] = {}

    def update_item(name: str, official_value, native_value, atol: float, kind: str = "float") -> None:
        if kind == "bool":
            value = float(official_value == native_value)
            item = items.setdefault(name, {"kind": kind, "max_abs": 0.0, "max_rel": 0.0, "passed": True, "atol": atol})
            item["passed"] = item["passed"] and bool(value)
            item["max_abs"] = max(item["max_abs"], 1.0 - value)
            return
        metric = _metric(np.asarray(official_value), np.asarray(native_value), atol, rel_tol)
        item = items.setdefault(name, {
            "kind": kind, "max_abs": 0.0, "max_rel": 0.0, "max_scaled_error": 0.0,
            "failed_count": 0, "first_failed_index": None, "passed": True, "atol": atol,
        })
        item["max_abs"] = max(item["max_abs"], metric["max_abs"])
        item["max_rel"] = max(item["max_rel"], metric["max_rel"])
        item["max_scaled_error"] = max(item["max_scaled_error"], metric["max_scaled_error"])
        item["failed_count"] += metric["failed_count"]
        if metric["first_failed_index"] is not None and item["first_failed_index"] is None:
            item["first_failed_index"] = metric["first_failed_index"]
        item["passed"] = item["passed"] and metric["max_scaled_error"] <= 1.0

    try:
        official_obs = _actor_obs(official.reset()[0])[0]
        if backend == "mjlab":
            native_obs = native.reset()[0]
            native_qpos = native._raw.sim.data.qpos.detach().cpu().numpy().reshape(-1)
            native_qvel = native._raw.sim.data.qvel.detach().cpu().numpy().reshape(-1)
        else:
            native_obs = native._obs()[0]
            native_qpos = native.datas[0].qpos
            native_qvel = native.datas[0].qvel
        official_qpos = official.sim.data.qpos.detach().cpu().numpy().reshape(-1)
        official_qvel = official.sim.data.qvel.detach().cpu().numpy().reshape(-1)
        update_item("reset.qpos", official_qpos, native_qpos, state_atol, "state")
        update_item("reset.qvel", official_qvel, native_qvel, state_atol, "state")
        for name, (start, end) in OBS_BLOCKS.items():
            update_item(f"reset.obs.{name}", official_obs[start:end], native_obs[start:end], obs_atol, "obs")
        records.append({"step": -1, "phase": "reset"})

        for step in range(steps):
            out_o = official.step(torch.zeros(1, 22))
            out_n = native.step(np.zeros((1, 22), dtype=np.float32))
            official_obs = _actor_obs(out_o[0])[0]
            native_obs = out_n[0][0]
            for name, (start, end) in OBS_BLOCKS.items():
                update_item(f"step.obs.{name}", official_obs[start:end], native_obs[start:end], obs_atol, "obs")

            official_qpos = official.sim.data.qpos.detach().cpu().numpy().reshape(-1)
            official_qvel = official.sim.data.qvel.detach().cpu().numpy().reshape(-1)
            if backend == "mjlab":
                native_qpos = native._raw.sim.data.qpos.detach().cpu().numpy().reshape(-1)
                native_qvel = native._raw.sim.data.qvel.detach().cpu().numpy().reshape(-1)
            else:
                native_qpos = native.datas[0].qpos
                native_qvel = native.datas[0].qvel
            update_item("step.qpos", official_qpos, native_qpos, state_atol, "state")
            update_item("step.qvel", official_qvel, native_qvel, state_atol, "state")

            official_reward = float(out_o[1][0])
            native_reward = float(out_n[1][0])
            update_item("step.reward.total", official_reward, native_reward, reward_atol, "reward")
            official_terms = _official_terms(official)
            for name, value in official_terms.items():
                native_name = name if backend == "mjlab" else REWARD_NAME_MAP[name]
                native_value = out_n[3]["terms"][native_name]
                if backend != "mjlab":
                    native_value = native_value[0]
                update_item(f"step.reward.{native_name}", value[0], float(native_value), term_atol, "reward_term")

            official_done = bool(out_o[2][0]) or bool(out_o[3][0])
            native_done = bool(out_n[2][0])
            official_timeout = bool(out_o[4].get("time_outs", torch.zeros(1))[0])
            native_timeout = bool(out_n[3]["time_outs"][0])
            update_item("step.done", official_done, native_done, 0.0, "bool")
            update_item("step.timeout", official_timeout, native_timeout, 0.0, "bool")
            records.append(
                {
                    "step": step,
                    "phase": "step",
                    "official_reward": official_reward,
                    "native_reward": native_reward,
                    "official_done": official_done,
                    "native_done": native_done,
                }
            )
            if official_done or native_done:
                break
    finally:
        official.close()
        native.close()

    failed = [name for name, item in items.items() if not item["passed"]]
    return {
        "motion_file": str(motion_file),
        "backend": backend,
        "npu_physics_claim": False,
        "steps": len(records) - 1,
        "passed": not failed,
        "failed_items": failed,
        "tolerances": {
            "obs_atol": obs_atol,
            "reward_atol": reward_atol,
            "state_atol": state_atol,
            "term_atol": term_atol,
            "rel_tol": rel_tol,
        },
        "items": items,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", default=os.environ.get("Q1_MOTION"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--obs-atol", type=float, default=1e-5)
    parser.add_argument("--reward-atol", type=float, default=1e-5)
    parser.add_argument("--state-atol", type=float, default=1e-5)
    parser.add_argument("--term-atol", type=float, default=1e-5)
    parser.add_argument("--rel-tol", type=float, default=0.01)
    parser.add_argument("--backend", choices=("mjlab", "native"), default="mjlab")
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-fail", action="store_true", help="只报告不返回非零退出码")
    args = parser.parse_args()
    if not args.motion:
        raise SystemExit("必须提供 --motion 或设置 Q1_MOTION")
    result = run_parity(
        args.motion,
        args.steps,
        args.obs_atol,
        args.reward_atol,
        args.state_atol,
        args.term_atol,
        args.rel_tol,
        backend=args.backend,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if not result["passed"] and not args.no_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
