"""Replay the official mjlab adapter with identical GPU-golden actions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def _metric(name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> dict:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return {"name": name, "pass": False, "shape_a": list(actual.shape), "shape_b": list(expected.shape)}
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    failed = ~np.isfinite(diff) | (diff > tolerance)
    return {
        "name": name,
        "shape": list(actual.shape),
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "failed_elements": int(np.count_nonzero(failed)),
        "atol": atol,
        "rtol": rtol,
        "pass": not bool(np.any(failed)),
    }


def run(args) -> dict:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "ascend/src"))
    sys.path.insert(0, str(args.official))
    sys.path.insert(0, str(args.official.parent / "mjlab/src"))
    from q1_ascend.envs.mjlab_env import MjlabVecEnv
    from q1_ascend.tools.parity import build_mjlab_env

    sources = []
    actions = []
    for seed in args.seeds:
        for mode in ("zero", "script", "policy"):
            path = args.golden / "dynamics" / f"seed_{seed}" / f"{mode}_native_mujoco_500.npz"
            with np.load(path, allow_pickle=False) as archive:
                actions.append(archive["action"][: args.steps, 0])
            sources.append({"seed": seed, "mode": mode, "source": path.name})
    actions = np.stack(actions)
    nenv = actions.shape[0]

    official = build_mjlab_env(nenv, str(args.official / "src/assets/motions/q1/q1_getUp.npz"))
    official.seed(0)
    adapter = MjlabVecEnv(
        num_envs=nenv,
        device="cpu",
        motion_file=str(args.official / "src/assets/motions/q1/q1_getUp.npz"),
        seed=0,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
        official_stack=str(args.official),
        disable_events=True,
    )
    official.reset()
    adapter.reset()
    reference = {name: [] for name in ("qpos", "qvel", "obs", "reward", "done", "time_outs")}
    candidate = {name: [] for name in reference}
    official_seconds = 0.0
    adapter_seconds = 0.0
    try:
        for step in range(args.steps):
            action = actions[:, step]
            started = time.perf_counter()
            out_o = official.step(torch.as_tensor(action, dtype=torch.float32))
            official_seconds += time.perf_counter() - started
            started = time.perf_counter()
            out_n = adapter.step(action)
            adapter_seconds += time.perf_counter() - started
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
    finally:
        official.close()
        adapter.close()

    reference = {name: np.stack(value) for name, value in reference.items()}
    candidate = {name: np.stack(value) for name, value in candidate.items()}
    failures = {}
    for name in reference:
        diff = np.abs(candidate[name].astype(np.float64) - reference[name].astype(np.float64))
        tolerance = args.atol + args.rtol * np.abs(reference[name].astype(np.float64))
        failed = ~np.isfinite(diff) | (diff > tolerance)
        failures[name] = {
            "failed_elements": int(np.count_nonzero(failed)),
            "first_failed_step": int(np.flatnonzero(np.any(failed, axis=tuple(range(1, failed.ndim))))[0] + 1)
            if np.any(failed)
            else None,
        }
    checkpoints = {}
    for steps in (20, 100, 500):
        if steps > args.steps:
            continue
        checkpoints[str(steps)] = {
            name: _metric(name, candidate[name][steps - 1], reference[name][steps - 1], args.atol, args.rtol)
            for name in reference
        }
    result = {
        "schema": "q1-official-adapter-replay-v1",
        "scope": "official mjlab physics on both sides; validates adapter/action/obs/reward/done parity, not NPU physics",
        "steps": args.steps,
        "trajectories": nenv,
        "sources": sources,
        "timing": {
            "official_seconds": official_seconds,
            "adapter_seconds": adapter_seconds,
            "adapter_boundary_metrics": adapter.boundary_metrics,
        },
        "failures": failures,
        "checkpoints": checkpoints,
        "pass": all(row["failed_elements"] == 0 for row in failures.values()),
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trajectories.npz",
        **{f"reference_{name}": value for name, value in reference.items()},
        **{f"candidate_{name}": value for name, value in candidate.items()},
        sources=np.asarray(json.dumps(sources)),
    )
    _write(output / "summary.json", result)
    return result


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=repo / "reports/gpu_precision_replay_2026-12-24")
    parser.add_argument("--official", type=Path, default=repo.parent / "primebot_rl_mjlab")
    parser.add_argument("--output", type=Path, default=repo / "reports/official_adapter_replay_2026-12-26")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123, 2026])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("steps 必须 >= 1")
    for name in ("golden", "official", "output"):
        setattr(args, name, getattr(args, name).resolve())
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
