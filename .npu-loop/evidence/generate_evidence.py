"""Regenerate Phase 1 evidence from raw reports and the locked contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(__file__).resolve().parent


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    contract = yaml.safe_load((ROOT / ".npu-loop/contract.yaml").read_text())
    golden = ROOT / contract["target"]["baseline_ref"]["golden_root"]
    manifest = _load(golden / "manifest.json")["manifest"]
    policy = _load(ROOT / "reports/npu_precision_replay_2026-12-24/policy_ppo_onnx.json")
    reset = _load(ROOT / "reports/npu_precision_replay_2026-12-24/operator_reset_parity.json")
    trajectory_ops = _load(ROOT / "reports/npu_precision_replay_2026-12-24/operator_trajectory_parity.json")
    fp64 = _load(ROOT / "reports/fp64_oracle_alignment_2026-12-25/summary.json")
    npu = _load(ROOT / "reports/npu_no_contact_replay_2026-12-25/summary.json")
    compare_npu = _load(ROOT / "reports/official_physics_comparison_2026-12-26/npu/summary.json")
    accuracy = _load(ROOT / "reports/npu_loop_2026-12-26/accuracy_suite.json")
    native_accuracy = _load(ROOT / "reports/accuracy_suite_2026-12-24.json")
    official_adapter = _load(ROOT / "reports/official_adapter_replay_2026-12-26/summary.json")
    npu_policy = _load(ROOT / "reports/npu_policy_official_replay_2026-12-26/summary.json")

    import sys

    sys.path.insert(0, str(ROOT / "ascend/src"))
    from q1_ascend.envs.q1_model import XML, build_q1_model
    from q1_ascend.physics.spec import Q1Spec

    model = build_q1_model(XML)
    model_buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=model_buffer)
    fingerprint = Q1Spec.from_model(model, XML).fingerprint()
    fingerprint.update(
        {
            "official_control": contract["target"]["official_control"],
            "checkpoint_sha256": manifest["sha256"]["checkpoint"],
            "gpu_golden_manifest": str(golden / "manifest.json"),
            "model_mjb_sha256": hashlib.sha256(model_buffer.tobytes()).hexdigest(),
            "runtime_options": {
                "ccd_iterations": int(model.opt.ccd_iterations),
                "ls_iterations": int(model.opt.ls_iterations),
                "ls_tolerance": float(model.opt.ls_tolerance),
                "disableflags": int(model.opt.disableflags),
                "enableflags": int(model.opt.enableflags),
                "geom_friction_sha256": hashlib.sha256(np.asarray(model.geom_friction, dtype=np.float64).tobytes()).hexdigest(),
                "geom_condim_sha256": hashlib.sha256(np.asarray(model.geom_condim, dtype=np.int32).tobytes()).hexdigest(),
                "geom_contype_sha256": hashlib.sha256(np.asarray(model.geom_contype, dtype=np.int32).tobytes()).hexdigest(),
                "geom_conaffinity_sha256": hashlib.sha256(np.asarray(model.geom_conaffinity, dtype=np.int32).tobytes()).hexdigest(),
                "jnt_margin_sha256": hashlib.sha256(np.asarray(model.jnt_margin, dtype=np.float64).tobytes()).hexdigest(),
                "dof_damping_sha256": hashlib.sha256(np.asarray(model.dof_damping, dtype=np.float64).tobytes()).hexdigest(),
                "body_mass_sha256": hashlib.sha256(np.asarray(model.body_mass, dtype=np.float64).tobytes()).hexdigest(),
                "body_inertia_sha256": hashlib.sha256(np.asarray(model.body_inertia, dtype=np.float64).tobytes()).hexdigest(),
                "body_ipos_sha256": hashlib.sha256(np.asarray(model.body_ipos, dtype=np.float64).tobytes()).hexdigest(),
                "body_iquat_sha256": hashlib.sha256(np.asarray(model.body_iquat, dtype=np.float64).tobytes()).hexdigest(),
                "dof_armature_sha256": hashlib.sha256(np.asarray(model.dof_armature, dtype=np.float64).tobytes()).hexdigest(),
                "joint_range_sha256": hashlib.sha256(np.asarray(model.jnt_range, dtype=np.float64).tobytes()).hexdigest(),
                "joint_solref_sha256": hashlib.sha256(np.asarray(model.jnt_solref, dtype=np.float64).tobytes()).hexdigest(),
                "joint_solimp_sha256": hashlib.sha256(np.asarray(model.jnt_solimp, dtype=np.float64).tobytes()).hexdigest(),
                "actuator_gainprm_sha256": hashlib.sha256(np.asarray(model.actuator_gainprm, dtype=np.float64).tobytes()).hexdigest(),
                "actuator_biasprm_sha256": hashlib.sha256(np.asarray(model.actuator_biasprm, dtype=np.float64).tobytes()).hexdigest(),
                "actuator_forcerange_sha256": hashlib.sha256(np.asarray(model.actuator_forcerange, dtype=np.float64).tobytes()).hexdigest(),
            },
        }
    )
    (EVIDENCE / "model_fingerprint.json").write_text(
        json.dumps(fingerprint, indent=2, ensure_ascii=False)
    )

    reset_items = accuracy["official_dynamic"]["items"]
    boundary = _load(EVIDENCE / "boundary_metrics.json")
    reset_obs_pass = all(
        value["passed"] for name, value in reset_items.items() if name.startswith("reset.obs.")
    )
    coverage = {
        "policy_actor_critic_action": "PASS" if policy["pass"] else "FAIL",
        "ppo_gradients_parameters": "NOT_VERIFIED",
        "ppo_evidence_issue": "Initial state reconstructed from golden final parameters and gradients; final parameter comparison is circular.",
        "ppo_loss": "NOT_VERIFIED",
        "onnx_cpu_provider": "PASS" if policy["onnx"]["npu_vs_onnx_cpu"]["pass"] else "FAIL",
        "onnx_npu_provider": "NOT_TESTED",
        "obs_reward_random_3_step_self_parity": "NOT_VERIFIED",
        "obs_reward_golden_reset": "NOT_VERIFIED",
        "official_adapter_dynamic_20": "PASS" if accuracy["official_dynamic"]["passed"] else "FAIL",
        "official_adapter_rollout_20_100_500": "PASS" if official_adapter["pass"] else "FAIL",
        "npu_policy_official_rollout_500": "PASS" if npu_policy["pass"] else "FAIL",
        "official_boundary_tensor_api": "PASS" if all(value == 0 for value in boundary["tensor_delta"].values()) else "FAIL",
        "official_boundary_numpy_measurement": "PASS" if boundary["numpy_delta"]["host_transfers"] > 0 else "FAIL",
        "native_vs_official_dynamic_9": "PASS" if native_accuracy["official_dynamic"]["passed"] else "FAIL",
        "ppo_update_random_init_self_parity": "PASS" if accuracy["ppo_update"]["passed"] else "FAIL",
        "reset_rigid_body_operators": "PASS" if reset["pass"] else "FAIL",
        "reset_obs_components": "PASS" if reset_obs_pass else "FAIL",
        "reset_reward_done_api": "NOT_APPLICABLE",
        "nonreset_rnea_mass_jacobian_108_states": "PASS" if trajectory_ops["pass"] else "FAIL",
        "nonreset_fk_108_states": "PASS" if trajectory_ops["operators"].get("fk", {}).get("pass") else "NOT_VERIFIED",
        "fp64_no_contact_20_100_500": "PASS" if fp64["pass"] else "FAIL",
        "npu_no_contact_single_step": "PASS" if compare_npu["first_failure"] is None else "FAIL",
        "npu_no_contact_500": "PASS" if npu["pass"] else "FAIL",
        "official_contact_physics": "NOT_IMPLEMENTED",
        "official_full_closed_loop": "NOT_IMPLEMENTED",
    }
    baseline = {
        "repository_commit": "bcc28a554b2ac2bbff260430683d7e0bec893bc0",
        "golden_checkpoint_sha256": manifest["sha256"]["checkpoint"],
        "coverage": coverage,
        "purity_violations": [
            "ascend/src/q1_ascend/physics/no_contact.py:209-237 hidden CPU solve and unmeasured H2D/D2H in NPU physics adapter",
            "ascend/src/q1_ascend/training/ppo.py:516-633 host sync lacks unified boundary measurement",
        ],
        "official_boundary_sync": [
            "ascend/src/q1_ascend/envs/tracking_env.py:824 policy↔CPU sim boundary",
            "ascend/src/q1_ascend/envs/vec_env.py:377 policy↔CPU sim boundary",
        ],
        "official_features_missing": [
            "contact",
            "self_collision",
            "friction",
            "CCD",
            "warmstart",
            "full reset/done/delay closed loop",
        ],
        "official_realtime_sla": "NOT_DEFINED",
    }
    for name in ("baseline_audit.json", "precision_summary.json"):
        (EVIDENCE / name).write_text(json.dumps(baseline, indent=2, ensure_ascii=False))

    with np.load(EVIDENCE / "trajectory.npz", allow_pickle=False) as data:
        gate = {}
        for field, atol_key, rtol_key in (
            ("qpos", "qpos_atol", "qpos_rtol"),
            ("qvel", "qvel_atol", "qvel_rtol"),
            ("qacc", "qacc_atol", "qacc_rtol"),
        ):
            actual = data[f"candidate_{field}"]
            expected = data[f"reference_{field}"]
            atol = contract["precision_contract"]["npu_no_contact"][atol_key]
            rtol = contract["precision_contract"]["npu_no_contact"][rtol_key]
            failed = (
                ~np.isfinite(actual)
                | ~np.isfinite(expected)
                | (np.abs(actual - expected) > atol + rtol * np.abs(expected))
            )
            gate[field] = {
                "failed_elements": int(np.count_nonzero(failed)),
                "first_failed_control_step": int(np.flatnonzero(np.any(failed, axis=(1, 2)))[0] + 1)
                if np.any(failed)
                else None,
                "atol": atol,
                "rtol": rtol,
                "pass": not bool(np.any(failed)),
            }
        gate["limit_count_mismatch"] = int(
            np.count_nonzero(data["candidate_limit_counts"] != data["reference_limit_counts"])
        )
        gate["limit_row_set"] = {
            "status": "NOT_VERIFIABLE",
            "pass": False,
            "reason": "trajectory artifact stores limit counts but not per-step joint/side row identifiers",
        }
        gate["kkt"] = {
            "max": float(data["kkt_residual"].max()),
            "limit": contract["precision_contract"]["npu_no_contact"]["kkt_max"],
            "pass": bool(data["kkt_residual"].max() <= contract["precision_contract"]["npu_no_contact"]["kkt_max"]),
        }
        gate["pass"] = bool(
            gate["limit_count_mismatch"] == 0
            and all(gate[name]["pass"] for name in ("qpos", "qvel", "qacc", "limit_row_set", "kkt"))
        )
        (EVIDENCE / "trajectory_gate.json").write_text(
            json.dumps(gate, indent=2, ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
