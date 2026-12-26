"""Stage-wise comparison of a Q1 physics adapter against the official library."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


def _metric(name: str, actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float) -> dict:
    actual = np.asarray(actual)
    reference = np.asarray(reference)
    if actual.shape != reference.shape:
        return {"name": name, "pass": False, "shape_a": list(actual.shape), "shape_b": list(reference.shape)}
    diff = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    tolerance = atol + rtol * np.abs(reference.astype(np.float64))
    return {
        "name": name,
        "shape": list(actual.shape),
        "finite": bool(np.isfinite(actual).all() and np.isfinite(reference).all()),
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "failed_elements": int(np.count_nonzero(~np.isfinite(diff) | (diff > tolerance))),
        "atol": atol,
        "rtol": rtol,
        "pass": bool(np.isfinite(actual).all() and np.isfinite(reference).all() and np.all(diff <= tolerance)),
    }


def run(args) -> dict:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "ascend/src"))
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.config import ActuatorCfg, EntityCfg
    from q1_ascend.physics.diagnostics import PhysicsDiagnostics, StageTrace
    from q1_ascend.physics.dynamics import (
        jacobian_npu,
        mass_matrix_crba_npu,
        mass_matrix_npu,
        rnea_npu,
    )
    from q1_ascend.physics.fp64_oracle import FPOracle
    from q1_ascend.physics.no_contact import NoContactStepper
    from q1_ascend.physics.operators import batched_fk_npu
    from q1_ascend.physics.reference import jacobian_mujoco, rnea_mujoco
    from q1_ascend.physics.spec import Q1Spec

    xml = args.official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
    model = build_q1_model(str(xml))
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    spec = Q1Spec.from_model(model, xml)
    topology = EntityCfg().build(model)
    actuator = ActuatorCfg().build(model)
    source = args.golden / "dynamics" / f"seed_{args.seed}" / f"{args.mode}_native_mujoco_500.npz"
    with np.load(source, allow_pickle=False) as archive:
        qpos = archive["qpos"][args.frame, 0].copy()
        qvel = archive["qvel"][args.frame, 0].copy()
        action = archive["action"][args.frame, 0].copy()
    target = actuator.target_numpy(action)

    forward = mujoco.MjData(model)
    forward.qpos[:] = qpos
    forward.qvel[:] = qvel
    forward.ctrl[:] = 0.0
    forward.ctrl[actuator.actuator_ids] = target
    mujoco.mj_forward(model, forward)
    mass_reference = np.empty((28, 28), dtype=np.float64)
    mujoco.mj_fullM(model, mass_reference, forward.qM)
    jacp_reference, jacr_reference = jacobian_mujoco(model, spec.body_ids, qpos[None])
    step = mujoco.MjData(model)
    step.qpos[:] = qpos
    step.qvel[:] = qvel
    step.ctrl[:] = 0.0
    step.ctrl[actuator.actuator_ids] = target
    mujoco.mj_step(model, step)

    diagnostics = PhysicsDiagnostics(
        metadata={
            "source": str(source),
            "seed": args.seed,
            "mode": args.mode,
            "frame": args.frame,
            "backend": args.backend,
            "device": args.device,
            "spec": spec.fingerprint(),
        }
    )

    if args.backend == "npu":
        qp = torch.from_numpy(qpos[None].astype(np.float32)).to(args.device)
        qv = torch.from_numpy(qvel[None].astype(np.float32)).to(args.device)
        target32 = torch.from_numpy(target[None].astype(np.float32)).to(args.device)
        mass_function = mass_matrix_crba_npu if args.mass_backend == "crba" else mass_matrix_npu
        jacp_candidate, jacr_candidate = jacobian_npu(qp, topology)
        candidate = {
            "fk": batched_fk_npu(qp, topology).cpu().numpy()[0],
            "rnea": rnea_npu(qp, qv, torch.zeros_like(qv), topology).cpu().numpy()[0],
            "mass": mass_function(qp, topology).cpu().numpy()[0],
            "jacp": jacp_candidate.cpu().numpy()[0],
            "jacr": jacr_candidate.cpu().numpy()[0],
            "actuator": actuator.force_torch(qp, qv, target32)[0].cpu().numpy()[0],
        }
        stepper = NoContactStepper(model, topology, device=args.device, mass_backend=args.mass_backend)
        stepper.reset(qp, qv)
        qacc = stepper.substep(target32)
        full = {
            "qacc_smooth": stepper.last_qacc_smooth.cpu().numpy()[0],
            "qacc": qacc.cpu().numpy()[0],
            "qacc_implicit": stepper.last_qacc_implicit.cpu().numpy()[0],
            "qvel": stepper.qvel.cpu().numpy()[0],
            "qpos": stepper.qpos.cpu().numpy()[0],
        }
        diagnostics.counters = {
            "cpu_solve": stepper.cpu_solve_count,
            "diagnostic_forward": 0,
            "constraint_forward": 0,
        }
    else:
        oracle = FPOracle(model)
        oracle.reset(qpos, qvel)
        result = oracle.substep(target)
        candidate = {}
        full = {
            "qacc_smooth": result.qacc_smooth,
            "qacc": result.qacc,
            "qacc_implicit": result.qacc_implicit,
            "qvel": result.qvel,
            "qpos": result.qpos,
        }
        diagnostics.counters = {
            "cpu_solve": oracle.linear_solve_count,
            "diagnostic_forward": oracle.diagnostic_forward_count,
            "constraint_forward": oracle.constraint_forward_count,
        }

    reference = {
        "fk": np.concatenate((forward.xpos[list(spec.body_ids)], forward.xquat[list(spec.body_ids)]), axis=1),
        "rnea": rnea_mujoco(model, qpos[None], qvel[None], np.zeros((1, 28)))[0],
        "mass": mass_reference,
        "jacp": jacp_reference[0],
        "jacr": jacr_reference[0],
        "actuator": forward.qfrc_actuator + forward.qfrc_passive,
    }
    tolerances = {
        "fk": (1e-5, 1e-4),
        "rnea": (1e-3, 1e-4),
        "mass": (1e-5, 1e-4),
        "jacp": (1e-5, 1e-4),
        "jacr": (1e-5, 1e-4),
        "actuator": (1e-5, 1e-4),
    }
    for name in (("fk", "rnea", "mass", "jacp", "jacr", "actuator") if candidate else ()):
        atol, rtol = tolerances[name]
        diagnostics.add_stage(
            StageTrace(
                name=name,
                reference={name: reference[name]},
                candidate={name: candidate[name]},
                metrics={name: _metric(name, candidate[name], reference[name], atol, rtol)},
            )
        )
    full_reference = {
        "qacc_smooth": forward.qacc_smooth,
        "qacc": step.qacc,
        "qacc_implicit": (step.qvel - qvel) / model.opt.timestep,
        "qvel": step.qvel,
        "qpos": step.qpos,
    }
    full_tolerances = {
        "qacc_smooth": (5e-4, 1e-4),
        "qacc": (5e-4, 1e-4),
        "qacc_implicit": (1e-5, 1e-3),
        "qvel": (1e-5, 1e-3),
        "qpos": (1e-5, 1e-3),
    }
    for name, value in full_reference.items():
        atol, rtol = full_tolerances[name]
        diagnostics.add_stage(
            StageTrace(
                name=f"step_{name}",
                reference={name: value},
                candidate={name: full[name]},
                metrics={name: _metric(name, full[name], value, atol, rtol)},
            )
        )
    diagnostics.save(args.output)
    return {
        "first_failure": diagnostics.first_failure(),
        "stages": {stage.name: stage.metrics for stage in diagnostics.stages},
        "counters": diagnostics.counters,
        "output": str(args.output),
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=repo / "reports/gpu_precision_replay_2026-12-24")
    parser.add_argument("--official", type=Path, default=repo.parent / "primebot_rl_mjlab")
    parser.add_argument("--output", type=Path, default=repo / "reports/official_physics_comparison")
    parser.add_argument("--backend", choices=("fp64_oracle", "npu"), default="npu")
    parser.add_argument("--mass-backend", choices=("rnea", "crba"), default="rnea")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("zero", "script", "policy"), default="policy")
    parser.add_argument("--frame", type=int, default=10)
    args = parser.parse_args()
    for name in ("golden", "official", "output"):
        setattr(args, name, getattr(args, name).resolve())
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
