"""Closed-loop NPU policy replay on the official mjlab adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def _metric(name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> dict:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    failed = ~np.isfinite(diff) | (diff > tolerance)
    return {
        "name": name,
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "failed_elements": int(np.count_nonzero(failed)),
        "first_failed_step": int(np.flatnonzero(np.any(failed, axis=tuple(range(1, failed.ndim))))[0] + 1)
        if np.any(failed)
        else None,
        "atol": atol,
        "rtol": rtol,
        "pass": not bool(np.any(failed)),
    }


def run(args) -> dict:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "ascend/src"))
    sys.path.insert(0, str(args.official))
    sys.path.insert(0, str(args.official.parent / "mjlab/src"))
    from q1_ascend.envs.mjlab_env import MjlabVecEnv
    from q1_ascend.tools.parity import build_mjlab_env

    from benchmark.gpu_precision import load_official_policy

    motion = str(args.official / "src/assets/motions/q1/q1_getUp.npz")
    with np.load(args.golden / "dynamics" / f"seed_{args.seed}/policy_native_mujoco_500.npz", allow_pickle=False) as archive:
        golden_actions = archive["action"][: args.steps, 0]
    policy = load_official_policy(str(args.checkpoint), args.device).eval()
    cpu_policy = load_official_policy(str(args.checkpoint), "cpu").eval()
    official = build_mjlab_env(1, motion)
    official.seed(args.seed)
    adapter = MjlabVecEnv(
        1,
        device="cpu",
        motion_file=motion,
        seed=args.seed,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
        official_stack=str(args.official),
        disable_events=True,
    )
    obs_o = official.reset()[0]["actor"].detach().cpu().numpy()
    adapter.reset()
    actions = []
    cpu_actions = []
    reference = {name: [] for name in ("qpos", "qvel", "obs", "reward", "done", "time_outs")}
    candidate = {name: [] for name in reference}
    try:
        with torch.inference_mode():
            for step in range(args.steps):
                action = policy(torch.from_numpy(obs_o).to(args.device)).cpu().numpy().astype(np.float32)
                cpu_action = cpu_policy(torch.from_numpy(obs_o)).cpu().numpy().astype(np.float32)
                actions.append(action[0].copy())
                cpu_actions.append(cpu_action[0].copy())
                out_o = official.step(torch.from_numpy(action))
                out_n = adapter.step(action)
                time_outs_o = out_o[3]
                dones_o = out_o[2] | out_o[3]
                values_o = {
                    "qpos": official.sim.data.qpos.detach().cpu().numpy(),
                    "qvel": official.sim.data.qvel.detach().cpu().numpy(),
                    "obs": out_o[0]["actor"].detach().cpu().numpy(),
                    "reward": out_o[1].detach().cpu().numpy(),
                    "done": dones_o.detach().cpu().numpy(),
                    "time_outs": time_outs_o.detach().cpu().numpy(),
                }
                values_n = {
                    "qpos": adapter._raw.sim.data.qpos.detach().cpu().numpy(),
                    "qvel": adapter._raw.sim.data.qvel.detach().cpu().numpy(),
                    "obs": out_n[0],
                    "reward": out_n[1],
                    "done": out_n[2],
                    "time_outs": out_n[3]["time_outs"],
                }
                for name, values in reference.items():
                    values.append(values_o[name].copy())
                    candidate[name].append(values_n[name].copy())
                obs_o = values_o["obs"]
    finally:
        official.close()
        adapter.close()

    actions = np.stack(actions)
    cpu_actions = np.stack(cpu_actions)
    reference = {name: np.stack(value) for name, value in reference.items()}
    candidate = {name: np.stack(value) for name, value in candidate.items()}
    result = {
        "schema": "q1-npu-policy-official-replay-v1",
        "scope": "NPU policy closed loop on official mjlab CPU physics; not NPU physics",
        "steps": args.steps,
        "seed": args.seed,
        "action_npu_vs_cpu": _metric("action_npu_vs_cpu", actions, cpu_actions, args.atol, args.rtol),
        "action_npu_vs_gpu_golden_diagnostic": _metric("action_npu_vs_gpu_golden_diagnostic", actions, golden_actions, args.atol, args.rtol),
        "fields": {
            name: _metric(name, candidate[name], reference[name], args.atol, args.rtol)
            for name in reference
        },
        "adapter_boundary_metrics": adapter.boundary_metrics,
    }
    result["pass"] = result["action_npu_vs_cpu"]["pass"] and all(row["pass"] for row in result["fields"].values())
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trajectories.npz",
        actions=actions,
        cpu_actions=cpu_actions,
        golden_actions=golden_actions,
        **{f"reference_{name}": value for name, value in reference.items()},
        **{f"candidate_{name}": value for name, value in candidate.items()},
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=repo / "reports/gpu_precision_replay_2026-12-24")
    parser.add_argument("--official", type=Path, default=repo.parent / "primebot_rl_mjlab")
    parser.add_argument("--checkpoint", type=Path, default=repo.parent / "primebot_rl_mjlab/logs/rsl_rl/q1_tracking/2026-10-10_17-46-17/model_30000.pt")
    parser.add_argument("--output", type=Path, default=repo / "reports/npu_policy_official_replay_2026-12-26")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("steps 必须 >= 1")
    for name in ("golden", "official", "checkpoint", "output"):
        setattr(args, name, getattr(args, name).resolve())
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
