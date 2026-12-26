"""Validate the independent FP64 no-contact oracle against MuJoCo."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def _metric(name: str, actual: np.ndarray, expected: np.ndarray, atol: float) -> dict:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return {"name": name, "pass": False, "shape_a": list(actual.shape), "shape_b": list(expected.shape)}
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    diff = np.abs(actual - expected)
    return {
        "name": name,
        "shape": list(actual.shape),
        "finite": finite,
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "failed_elements": int(np.count_nonzero(~np.isfinite(diff) | (diff > atol))),
        "atol": atol,
        "pass": bool(finite and np.all(diff <= atol)),
    }


def run(args) -> dict:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "ascend/src"))
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.fp64_oracle import FPOracle

    xml = args.official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
    model = build_q1_model(str(xml))
    reference_model = copy.deepcopy(model)
    reference_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    oracle = FPOracle(model)
    sources = []
    initial_qpos = []
    initial_qvel = []
    actions = []
    for seed in args.seeds:
        for mode in ("zero", "script", "policy"):
            path = args.golden / "dynamics" / f"seed_{seed}" / f"{mode}_native_mujoco_500.npz"
            with np.load(path, allow_pickle=False) as archive:
                initial_qpos.append(archive["qpos"][0, 0])
                initial_qvel.append(archive["qvel"][0, 0])
                actions.append(archive["action"][: args.steps, 0])
            sources.append({"seed": seed, "mode": mode, "source": path.name})

    trajectories = len(sources)
    candidate_qpos = np.empty((trajectories, args.steps, 29), dtype=np.float64)
    candidate_qvel = np.empty((trajectories, args.steps, 28), dtype=np.float64)
    candidate_qacc = np.empty((trajectories, args.steps, 28), dtype=np.float64)
    reference_qpos = np.empty_like(candidate_qpos)
    reference_qvel = np.empty_like(candidate_qvel)
    reference_qacc = np.empty_like(candidate_qacc)
    active_limits = np.empty((trajectories, args.steps), dtype=np.int32)
    kkt_residual = np.empty((trajectories, args.steps), dtype=np.float64)
    oracle_seconds = 0.0
    reference_seconds = 0.0

    for row, source in enumerate(sources):
        oracle.reset(initial_qpos[row], initial_qvel[row])
        reference = mujoco.MjData(reference_model)
        reference.qpos[:] = initial_qpos[row]
        reference.qvel[:] = initial_qvel[row]
        for step in range(args.steps):
            action = actions[row][step]
            started = time.perf_counter()
            result = oracle.control_step(action)
            oracle_seconds += time.perf_counter() - started
            candidate_qpos[row, step] = result.qpos
            candidate_qvel[row, step] = result.qvel
            candidate_qacc[row, step] = result.qacc
            active_limits[row, step] = result.limit_joint_ids.size
            kkt_residual[row, step] = result.kkt_residual

            started = time.perf_counter()
            target = oracle.default_joint + 0.25 * action
            for _ in range(10):
                reference.ctrl[:] = 0.0
                reference.ctrl[oracle.actuator_ids] = target
                mujoco.mj_step(reference_model, reference)
            reference_qpos[row, step] = reference.qpos
            reference_qvel[row, step] = reference.qvel
            reference_qacc[row, step] = reference.qacc
            reference_seconds += time.perf_counter() - started

    checkpoints = {}
    for steps in (20, 100, 500):
        if steps > args.steps:
            continue
        index = steps - 1
        checkpoints[str(steps)] = {
            "qpos": _metric("qpos", candidate_qpos[:, index], reference_qpos[:, index], 1e-10),
            "qvel": _metric("qvel", candidate_qvel[:, index], reference_qvel[:, index], 1e-8),
            "qacc": _metric("qacc", candidate_qacc[:, index], reference_qacc[:, index], 1e-8),
        }

    per_trajectory = {}
    for row, source in enumerate(sources):
        key = f"seed_{source['seed']}/{source['mode']}"
        qpos_error = np.max(np.abs(candidate_qpos[row] - reference_qpos[row]), axis=1)
        qvel_error = np.max(np.abs(candidate_qvel[row] - reference_qvel[row]), axis=1)
        qacc_error = np.max(np.abs(candidate_qacc[row] - reference_qacc[row]), axis=1)
        per_trajectory[key] = {
            "finite": bool(
                np.isfinite(candidate_qpos[row]).all()
                and np.isfinite(candidate_qvel[row]).all()
                and np.isfinite(candidate_qacc[row]).all()
            ),
            "max_abs_qpos": float(qpos_error.max()),
            "max_abs_qvel": float(qvel_error.max()),
            "max_abs_qacc": float(qacc_error.max()),
            "first_qpos_over_1e_10": int(np.flatnonzero(qpos_error > 1e-10)[0] + 1) if np.any(qpos_error > 1e-10) else None,
            "first_qvel_over_1e_8": int(np.flatnonzero(qvel_error > 1e-8)[0] + 1) if np.any(qvel_error > 1e-8) else None,
            "first_qacc_over_1e_8": int(np.flatnonzero(qacc_error > 1e-8)[0] + 1) if np.any(qacc_error > 1e-8) else None,
            "active_limit_steps": int(np.count_nonzero(active_limits[row])),
            "first_limit_step": int(np.flatnonzero(active_limits[row])[0] + 1) if np.any(active_limits[row]) else None,
            "max_kkt_residual": float(kkt_residual[row].max()),
        }

    all_steps_pass = all(
        row["first_qpos_over_1e_10"] is None
        and row["first_qvel_over_1e_8"] is None
        and row["first_qacc_over_1e_8"] is None
        for row in per_trajectory.values()
    )
    result = {
        "schema": "q1-fp64-oracle-alignment-v1",
        "scope": "independent FP64 no-contact integration and joint-limit QP; MuJoCo supplies unconstrained dynamics terms and constraint regularization",
        "steps": args.steps,
        "trajectories": trajectories,
        "sources": sources,
        "timing": {
            "oracle_seconds": oracle_seconds,
            "reference_seconds": reference_seconds,
            "oracle_ms_per_control_step": oracle_seconds * 1000 / args.steps,
        },
        "counters": {
            "diagnostic_forward": oracle.diagnostic_forward_count,
            "constraint_forward": oracle.constraint_forward_count,
            "qp": oracle.qp_count,
            "linear_solve": oracle.linear_solve_count,
        },
        "checkpoints": checkpoints,
        "per_trajectory": per_trajectory,
        "max_kkt_residual": float(kkt_residual.max()),
        "all_steps_pass": all_steps_pass,
        "pass": bool(
            all_steps_pass
            and all(metric["pass"] for checkpoint in checkpoints.values() for metric in checkpoint.values())
            and all(row["finite"] for row in per_trajectory.values())
        ),
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trajectories.npz",
        candidate_qpos=candidate_qpos,
        candidate_qvel=candidate_qvel,
        candidate_qacc=candidate_qacc,
        reference_qpos=reference_qpos,
        reference_qvel=reference_qvel,
        reference_qacc=reference_qacc,
        active_limits=active_limits,
        kkt_residual=kkt_residual,
        sources=np.asarray(json.dumps(sources)),
    )
    _write(output / "summary.json", result)
    return result


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=repo / "reports/gpu_precision_replay_2026-12-24")
    parser.add_argument("--official", type=Path, default=repo.parent / "primebot_rl_mjlab")
    parser.add_argument("--output", type=Path, default=repo / "reports/fp64_oracle_alignment_2026-12-25")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123, 2026])
    parser.add_argument("--steps", type=int, default=500)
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
