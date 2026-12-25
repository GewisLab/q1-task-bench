"""Replay fixed-Q1 no-contact hybrid dynamics against contact-disabled MuJoCo."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def _metric(name: str, actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> dict:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return {"name": name, "pass": False, "shape_a": list(actual.shape), "shape_b": list(expected.shape)}
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    return {
        "name": name,
        "shape": list(actual.shape),
        "finite": finite,
        "max_abs": float(diff.max()) if actual.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if actual.size else 0.0,
        "max_scaled_error": float((diff / tolerance).max()) if actual.size else 0.0,
        "failed_elements": int(np.count_nonzero(~np.isfinite(diff) | (diff > tolerance))),
        "atol": atol,
        "rtol": rtol,
        "pass": bool(finite and np.all(diff <= tolerance)),
    }


def _model_summary(model) -> dict:
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "timestep": float(model.opt.timestep),
        "integrator": int(model.opt.integrator),
        "contact_disabled": bool(model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT)),
        "armature": sorted({float(value) for value in model.dof_armature}),
    }


def run(args) -> dict:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "ascend/src"))
    from q1_ascend.contracts import DEFAULT_JOINT_POS
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.no_contact import NoContactStepper
    from q1_ascend.physics.topology import Q1Topology

    if not args.device.startswith("npu") or not torch.npu.is_available():
        raise RuntimeError("无接触回放必须使用可用 NPU，禁止 CPU fallback")
    xml = args.official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
    model = build_q1_model(str(xml))
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
    topology = Q1Topology.from_model(model, body_ids)
    actuator_ids = np.asarray(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in DEFAULT_JOINT_POS],
        dtype=np.int64,
    )
    if np.any(actuator_ids < 0):
        raise ValueError("Q1 position actuator 不完整")
    default_joint = np.asarray([DEFAULT_JOINT_POS[name] for name in DEFAULT_JOINT_POS], dtype=np.float64)

    initial_qpos, initial_qvel, actions, sources = [], [], [], []
    for seed in args.seeds:
        for mode in ("zero", "script", "policy"):
            path = args.golden / "dynamics" / f"seed_{seed}" / f"{mode}_native_mujoco_500.npz"
            with np.load(path, allow_pickle=False) as archive:
                initial_qpos.append(archive["qpos"][0, 0])
                initial_qvel.append(archive["qvel"][0, 0])
                actions.append(archive["action"][: args.steps, 0])
            sources.append({"seed": seed, "mode": mode, "source": path.name})
    qpos0 = np.stack(initial_qpos)
    qvel0 = np.stack(initial_qvel)
    action_batch = np.stack(actions)
    nenv = qpos0.shape[0]

    stepper = NoContactStepper(
        model, topology, device=args.device, solve_device="cpu", mass_backend=args.mass_backend
    )
    stepper.reset(
        torch.from_numpy(qpos0.astype(np.float32)).to(args.device),
        torch.from_numpy(qvel0.astype(np.float32)).to(args.device),
    )
    references = [mujoco.MjData(model) for _ in range(nenv)]
    for data, qpos, qvel in zip(references, qpos0, qvel0, strict=True):
        data.qpos[:] = qpos
        data.qvel[:] = qvel

    candidate_qpos = np.empty((args.steps, nenv, 29), dtype=np.float32)
    candidate_qvel = np.empty((args.steps, nenv, 28), dtype=np.float32)
    candidate_qacc = np.empty((args.steps, nenv, 28), dtype=np.float32)
    reference_qpos = np.empty((args.steps, nenv, 29), dtype=np.float64)
    reference_qvel = np.empty((args.steps, nenv, 28), dtype=np.float64)
    reference_qacc = np.empty((args.steps, nenv, 28), dtype=np.float64)
    candidate_limit_counts = np.empty((args.steps, nenv), dtype=np.int32)
    reference_limit_counts = np.empty((args.steps, nenv), dtype=np.int32)
    kkt_residual = np.empty(args.steps, dtype=np.float64)
    candidate_seconds = 0.0
    reference_seconds = 0.0

    for step in range(args.steps):
        action = torch.from_numpy(action_batch[:, step].astype(np.float32)).to(args.device)
        started = time.perf_counter()
        stepper.control_step(action)
        torch.npu.synchronize()
        candidate_seconds += time.perf_counter() - started
        candidate_qpos[step] = stepper.qpos.cpu().numpy()
        candidate_qvel[step] = stepper.qvel.cpu().numpy()
        candidate_qacc[step] = stepper.last_qacc.cpu().numpy()
        candidate_limit_counts[step] = stepper.last_limit_counts
        kkt_residual[step] = stepper.last_kkt_residual

        started = time.perf_counter()
        targets = default_joint[None] + 0.25 * action_batch[:, step]
        for row, data in enumerate(references):
            for _ in range(10):
                data.ctrl[:] = 0
                data.ctrl[actuator_ids] = targets[row]
                mujoco.mj_step(model, data)
            reference_qpos[step, row] = data.qpos
            reference_qvel[step, row] = data.qvel
            reference_qacc[step, row] = data.qacc
            reference_limit_counts[step, row] = data.nefc
        reference_seconds += time.perf_counter() - started

    qpos_fail = np.any(
        np.abs(candidate_qpos - reference_qpos)
        > args.atol + args.rtol * np.abs(reference_qpos),
        axis=2,
    )
    qvel_fail = np.any(
        np.abs(candidate_qvel - reference_qvel)
        > args.atol + args.rtol * np.abs(reference_qvel),
        axis=2,
    )
    qacc_fail = np.any(
        np.abs(candidate_qacc - reference_qacc)
        > args.qacc_atol + args.qacc_rtol * np.abs(reference_qacc),
        axis=2,
    )
    limit_mismatch = candidate_limit_counts != reference_limit_counts

    checkpoints = {}
    for steps in (20, 100, 500):
        if steps > args.steps:
            continue
        index = steps - 1
        checkpoints[str(steps)] = {
            "qpos": _metric("qpos", candidate_qpos[index], reference_qpos[index], args.atol, args.rtol),
            "qvel": _metric("qvel", candidate_qvel[index], reference_qvel[index], args.atol, args.rtol),
            "qacc": _metric("qacc", candidate_qacc[index], reference_qacc[index], args.qacc_atol, args.qacc_rtol),
        }

    per_trajectory = {}
    for row, source in enumerate(sources):
        key = f"seed_{source['seed']}/{source['mode']}"
        per_trajectory[key] = {
            "finite": bool(
                np.isfinite(candidate_qpos[:, row]).all()
                and np.isfinite(candidate_qvel[:, row]).all()
                and np.isfinite(candidate_qacc[:, row]).all()
            ),
            "candidate_limit_activation": bool(np.any(candidate_limit_counts[:, row])),
            "reference_limit_activation": bool(np.any(reference_limit_counts[:, row])),
            "limit_mismatch": bool(np.any(limit_mismatch[:, row])),
            "max_abs_qpos": float(np.max(np.abs(candidate_qpos[:, row] - reference_qpos[:, row]))),
            "max_abs_qvel": float(np.max(np.abs(candidate_qvel[:, row] - reference_qvel[:, row]))),
            "max_abs_qacc": float(np.max(np.abs(candidate_qacc[:, row] - reference_qacc[:, row]))),
            "first_qpos_over": int(np.flatnonzero(qpos_fail[:, row])[0] + 1) if np.any(qpos_fail[:, row]) else None,
            "first_qvel_over": int(np.flatnonzero(qvel_fail[:, row])[0] + 1) if np.any(qvel_fail[:, row]) else None,
            "first_qacc_over": int(np.flatnonzero(qacc_fail[:, row])[0] + 1) if np.any(qacc_fail[:, row]) else None,
            "first_candidate_limit_step": int(np.flatnonzero(candidate_limit_counts[:, row])[0] + 1) if np.any(candidate_limit_counts[:, row]) else None,
            "first_reference_limit_step": int(np.flatnonzero(reference_limit_counts[:, row])[0] + 1) if np.any(reference_limit_counts[:, row]) else None,
        }

    finite = all(row["finite"] for row in per_trajectory.values())
    limit_consistent = not np.any(limit_mismatch)
    all_steps_pass = not (np.any(qpos_fail) or np.any(qvel_fail) or np.any(qacc_fail))
    metrics_pass = all(
        metric["pass"] for checkpoint in checkpoints.values() for metric in checkpoint.values()
    )
    first_candidate_limit_step = int(np.flatnonzero(np.any(candidate_limit_counts, axis=1))[0] + 1) if np.any(candidate_limit_counts) else None
    first_reference_limit_step = int(np.flatnonzero(np.any(reference_limit_counts, axis=1))[0] + 1) if np.any(reference_limit_counts) else None
    first_limit_mismatch_step = int(np.flatnonzero(np.any(limit_mismatch, axis=1))[0] + 1) if np.any(limit_mismatch) else None
    result = {
        "schema": "q1-no-contact-replay-v2",
        "device": args.device,
        "scope": "experimental fixed-Q1 no-contact hybrid dynamics with joint limits; excludes contact, friction, CCD and warmstart",
        "model": _model_summary(model),
        "solve_device": "cpu_explicit",
        "mass_backend": args.mass_backend,
        "cpu_solve_count": stepper.cpu_solve_count,
        "steps": args.steps,
        "trajectories": nenv,
        "sources": sources,
        "timing": {
            "candidate_seconds": candidate_seconds,
            "reference_seconds": reference_seconds,
            "candidate_ms_per_control_step": candidate_seconds * 1000 / args.steps,
        },
        "checkpoints": checkpoints,
        "per_trajectory": per_trajectory,
        "candidate_limit_activation": bool(np.any(candidate_limit_counts)),
        "reference_limit_activation": bool(np.any(reference_limit_counts)),
        "first_candidate_limit_step": first_candidate_limit_step,
        "first_reference_limit_step": first_reference_limit_step,
        "first_limit_mismatch_step": first_limit_mismatch_step,
        "max_kkt_residual": float(kkt_residual.max()),
        "finite": finite,
        "limit_consistent": limit_consistent,
        "all_steps_pass": all_steps_pass,
        "metrics_pass": metrics_pass,
        "pass": bool(finite and limit_consistent and all_steps_pass and metrics_pass),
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
        candidate_limit_counts=candidate_limit_counts,
        reference_limit_counts=reference_limit_counts,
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
    parser.add_argument("--output", type=Path, default=repo / "reports/npu_no_contact_replay_2026-12-25")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123, 2026])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--qacc-atol", type=float, default=5e-4)
    parser.add_argument("--qacc-rtol", type=float, default=1e-4)
    parser.add_argument("--mass-backend", choices=("rnea", "crba"), default="rnea")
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
