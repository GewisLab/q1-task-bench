"""Teacher-forced attribution of NPU no-contact dynamics error."""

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


def _new_metric() -> dict:
    return {"count": 0, "max_abs": 0.0, "sum_sq": 0.0, "failed": 0, "first_fail": None}


def _update(metric: dict, diff: np.ndarray, tolerance: np.ndarray, location: tuple[int, int, int]) -> None:
    metric["count"] += diff.size
    metric["max_abs"] = max(metric["max_abs"], float(diff.max()))
    metric["sum_sq"] += float(np.sum(diff * diff))
    failed = diff > tolerance
    metric["failed"] += int(np.count_nonzero(failed))
    if np.any(failed) and metric["first_fail"] is None:
        metric["first_fail"] = {"seed": location[0], "mode": location[1], "control_step": location[2] + 1}


def _finish(metric: dict) -> dict:
    return {
        "count": metric["count"],
        "max_abs": metric["max_abs"],
        "rmse": float(np.sqrt(metric["sum_sq"] / metric["count"])) if metric["count"] else 0.0,
        "failed_elements": metric["failed"],
        "first_fail": metric["first_fail"],
    }


def run(args) -> dict:
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "ascend/src"))
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.dynamics import mass_matrix_npu, rnea_npu
    from q1_ascend.physics.no_contact import NoContactStepper
    from q1_ascend.physics.topology import Q1Topology

    xml = args.official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
    model = build_q1_model(str(xml))
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
    topology = Q1Topology.from_model(model, body_ids)
    stepper = NoContactStepper(model, topology, device=args.device, solve_device="cpu")
    actuator_ids = stepper._constraint_actuator_ids
    actuator_joints = model.actuator_trnid[actuator_ids, 0]
    actuator_dofs = model.jnt_dofadr[actuator_joints]
    actuator_gain = model.actuator_gainprm[actuator_ids, 0]
    actuator_bias = model.actuator_biasprm[actuator_ids, :3]
    force_low = model.actuator_forcerange[actuator_ids, 0]
    force_high = model.actuator_forcerange[actuator_ids, 1]
    passive_damping = model.dof_damping[actuator_dofs]
    passive_stiffness = model.jnt_stiffness[actuator_joints]
    springref = model.qpos0[model.jnt_qposadr[actuator_joints]]
    metrics = {
        name: _new_metric()
        for name in ("mass", "bias", "force", "rhs", "baseline", "mass_fp64", "bias_fp64", "force_fp64", "mass_force_fp64", "mass_bias_fp64", "bias_force_fp64", "mass_state_fp64", "force_state_fp64", "mass_force_state_fp64", "all_fp64")
    }
    worst = []
    state_data = mujoco.MjData(model)
    started = time.perf_counter()

    for seed in args.seeds:
        for mode_index, mode in enumerate(("zero", "script", "policy")):
            path = args.golden / "dynamics" / f"seed_{seed}" / f"{mode}_native_mujoco_500.npz"
            with np.load(path, allow_pickle=False) as archive:
                qpos = archive["qpos"][0, 0].copy()
                qvel = archive["qvel"][0, 0].copy()
                actions = archive["action"][: args.steps, 0]
            data = mujoco.MjData(model)
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            for control_step, action in enumerate(actions):
                target = stepper.default_joint.cpu().numpy().astype(np.float64) + 0.25 * action
                for substep in range(10):
                    data.ctrl[:] = 0.0
                    data.ctrl[stepper._constraint_actuator_ids] = target
                    mujoco.mj_forward(model, data)
                    mass64 = np.empty((28, 28), dtype=np.float64)
                    mujoco.mj_fullM(model, mass64, data.qM)
                    bias64 = data.qfrc_bias.copy()
                    force64 = data.qfrc_actuator + data.qfrc_passive
                    rhs64 = force64 - bias64
                    qacc_ref = data.qacc.copy()
                    qfrc_constraint = mass64 @ qacc_ref - rhs64

                    qp = torch.from_numpy(data.qpos[None].astype(np.float32)).to(args.device)
                    qv = torch.from_numpy(data.qvel[None].astype(np.float32)).to(args.device)
                    target32 = torch.from_numpy(target[None].astype(np.float32)).to(args.device)
                    stepper.reset(qp, qv)
                    force32 = stepper._actuation(target32).cpu().numpy()[0].astype(np.float64)
                    mass32 = mass_matrix_npu(qp, topology).cpu().numpy()[0].astype(np.float64)
                    bias32 = rnea_npu(qp, qv, torch.zeros_like(qv), topology).cpu().numpy()[0].astype(np.float64)
                    rhs32 = force32 - bias32

                    qpos_state = data.qpos.astype(np.float32).astype(np.float64)
                    qvel_state = data.qvel.astype(np.float32).astype(np.float64)
                    target_state = target.astype(np.float32).astype(np.float64)
                    state_data.qpos[:] = qpos_state
                    state_data.qvel[:] = qvel_state
                    state_data.ctrl[:] = 0.0
                    state_data.ctrl[actuator_ids] = target_state
                    mujoco.mj_forward(model, state_data)
                    mass_state64 = np.empty((28, 28), dtype=np.float64)
                    mujoco.mj_fullM(model, mass_state64, state_data.qM)
                    q = qpos_state[7:]
                    qd = qvel_state[6:]
                    force_state64 = np.zeros(28, dtype=np.float64)
                    actuator_force = (
                        actuator_gain * target_state
                        + actuator_bias[:, 0]
                        + actuator_bias[:, 1] * q
                        + actuator_bias[:, 2] * qd
                    )
                    actuator_force = np.clip(actuator_force, force_low, force_high)
                    force_state64[6:] = actuator_force - passive_damping * qd - passive_stiffness * (q - springref)

                    predictions = {
                        "baseline": np.linalg.solve(mass32, rhs32 + qfrc_constraint),
                        "mass_fp64": np.linalg.solve(mass64, rhs32 + qfrc_constraint),
                        "bias_fp64": np.linalg.solve(mass32, force32 - bias64 + qfrc_constraint),
                        "force_fp64": np.linalg.solve(mass32, force64 - bias32 + qfrc_constraint),
                        "mass_force_fp64": np.linalg.solve(mass64, force64 - bias32 + qfrc_constraint),
                        "mass_bias_fp64": np.linalg.solve(mass64, force32 - bias64 + qfrc_constraint),
                        "bias_force_fp64": np.linalg.solve(mass32, force64 - bias64 + qfrc_constraint),
                        "mass_state_fp64": np.linalg.solve(mass_state64, rhs32 + qfrc_constraint),
                        "force_state_fp64": np.linalg.solve(mass32, force_state64 - bias32 + qfrc_constraint),
                        "mass_force_state_fp64": np.linalg.solve(mass_state64, force_state64 - bias32 + qfrc_constraint),
                        "all_fp64": np.linalg.solve(mass64, rhs64 + qfrc_constraint),
                    }
                    tolerance = 5e-4 + 1e-4 * np.abs(qacc_ref)
                    location = (seed, mode_index, control_step)
                    for name, actual, expected in (
                        ("mass", mass32, mass64),
                        ("bias", bias32, bias64),
                        ("force", force32, force64),
                        ("rhs", rhs32, rhs64),
                    ):
                        _update(metrics[name], np.abs(actual - expected), np.full_like(expected, np.inf), location)
                    for name, prediction in predictions.items():
                        diff = np.abs(prediction - qacc_ref)
                        _update(metrics[name], diff, tolerance, location)
                    max_diff = float(np.max(np.abs(predictions["baseline"] - qacc_ref)))
                    if len(worst) < 10 or max_diff > worst[-1]["max_abs"]:
                        worst.append(
                            {
                                "seed": seed,
                                "mode": mode,
                                "control_step": control_step + 1,
                                "substep": substep + 1,
                                "max_abs": max_diff,
                                "dof": int(np.argmax(np.abs(predictions["baseline"] - qacc_ref))),
                            }
                        )
                        worst.sort(key=lambda row: row["max_abs"], reverse=True)
                        worst = worst[:10]
                    mujoco.mj_step(model, data)

    result = {
        "schema": "q1-no-contact-attribution-v1",
        "device": args.device,
        "scope": "teacher-forced smooth dynamics; constraint force held at FP64 reference",
        "steps": args.steps,
        "seeds": args.seeds,
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": {name: _finish(metric) for name, metric in metrics.items()},
        "worst_baseline": worst,
    }
    _write(args.output / "summary.json", result)
    return result


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=repo / "reports/gpu_precision_replay_2026-12-24")
    parser.add_argument("--official", type=Path, default=repo.parent / "primebot_rl_mjlab")
    parser.add_argument("--output", type=Path, default=repo / "reports/npu_precision_attribution_2026-12-26")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 123, 2026])
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("steps 必须 >= 1")
    for name in ("golden", "official", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    result = run(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
