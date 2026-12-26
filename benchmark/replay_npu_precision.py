"""Replay GPU golden precision inputs on Ascend and compare the results."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from compare_precision_npz import compare_file


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def _metric(name: str, actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float) -> dict:
    actual = np.asarray(actual)
    reference = np.asarray(reference)
    if actual.shape != reference.shape:
        return {
            "shape_a": list(actual.shape),
            "shape_b": list(reference.shape),
            "max_abs": None,
            "max_scaled_error": None,
            "failed_elements": int(max(actual.size, reference.size)),
            "pass": False,
        }
    diff = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    tolerance = atol + rtol * np.abs(reference.astype(np.float64))
    return {
        "shape": list(actual.shape),
        "max_abs": float(diff.max()),
        "max_scaled_error": float((diff / tolerance).max()),
        "failed_elements": int(np.count_nonzero(diff > tolerance)),
        "pass": bool(np.all(diff <= tolerance)),
    }


def run_policy_replay(golden: Path, checkpoint: Path, device: str, out: Path, atol: float, rtol: float) -> dict:
    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from q1_ascend.training.ppo import ActorCritic, PPOConfig, ppo_loss

    from benchmark.gpu_precision import load_official_policy

    if not device.startswith("npu") or not torch.npu.is_available():
        raise RuntimeError("黄金回放必须使用可用 NPU，禁止 CPU fallback")
    with np.load(golden / "policy/replay_tensors.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    policy = load_official_policy(str(checkpoint), device).eval()
    result: dict = {"device": device, "policy": {}, "ppo": {}, "onnx": {}}
    with torch.inference_mode():
        for batch in (1, 2, 63, 64, 129):
            obs = torch.from_numpy(data[f"policy_{batch}_actor_obs"]).to(device)
            critic_obs = torch.from_numpy(data[f"policy_{batch}_critic_obs"]).to(device)
            normalized = (obs - policy.normalizer_mean) / torch.sqrt(policy.normalizer_var + policy.eps)
            actual = {
                "action": policy(obs).cpu().numpy(),
                "actor": policy.actor_critic.actor(normalized).cpu().numpy(),
                "critic": policy.actor_critic.critic(critic_obs).squeeze(-1).cpu().numpy(),
            }
            for name, value in actual.items():
                key = f"policy_{batch}_{name}"
                result["policy"][key] = _metric(key, value, data[f"{key}_cpu"], atol, rtol)
        onnx_input = torch.from_numpy(data["onnx_input"]).to(device)
        result["onnx"]["npu_vs_onnx_cpu"] = _metric(
            "onnx", policy(onnx_input).cpu().numpy(), data["onnx_onnx_CPUExecutionProvider"], atol, rtol
        )

    net = ActorCritic(119, 22)
    # 黄金日志未保存随机初值；SGD 终态满足 p1 = p0 - lr * grad，反推 p0。
    initial = {
        name: torch.from_numpy(np.asarray(data[f"ppo_parameter_{name}"] + 1e-3 * data[f"ppo_gradient_{name}"]))
        for name, _ in net.named_parameters()
    }
    net.load_state_dict(initial)
    net = net.to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=1e-3)
    tensors = [torch.from_numpy(data[f"ppo_{name}"]).to(device) for name in (
        "obs", "actions", "old_logp", "advantages", "returns", "old_values"
    )]
    loss, metrics = ppo_loss(net, *tensors, PPOConfig())
    optimizer.zero_grad()
    loss.backward()
    for name, parameter in net.named_parameters():
        key = f"ppo_gradient_{name}"
        result["ppo"][key] = _metric(key, parameter.grad.cpu().numpy(), data[key], atol, rtol)
    optimizer.step()
    for name, parameter in net.named_parameters():
        key = f"ppo_parameter_{name}"
        result["ppo"][key] = _metric(key, parameter.detach().cpu().numpy(), data[key], atol, rtol)
    result["ppo_loss"] = float(loss.detach().cpu())
    result["ppo_metrics"] = {name: float(value.detach().cpu()) for name, value in metrics.items()}
    result["ppo_initial_state"] = "reconstructed_from_golden_sgd_parameters_and_gradients"
    result["pass"] = all(row["pass"] for group in ("policy", "ppo", "onnx") for row in result[group].values())
    _write(out / "policy_ppo_onnx.json", result)
    return result


def run_operator_replay(golden: Path, official: Path, device: str, out: Path, atol: float, rtol: float) -> dict:
    import mujoco
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
    from q1_ascend.physics.operators import batched_fk_npu
    from q1_ascend.physics.reference import (
        batched_fk_mujoco,
        jacobian_mujoco,
        mass_matrix_mujoco,
        rnea_mujoco,
    )
    from q1_ascend.physics.topology import Q1Topology

    xml = official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
    model = build_q1_model(str(xml))
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
    topology = Q1Topology.from_model(model, body_ids)
    with np.load(golden / "dynamics/reset_native_mujoco.npz", allow_pickle=False) as archive:
        qpos, qvel, qacc = (archive[name][0].astype(np.float32) for name in ("qpos", "qvel", "qacc"))
    qp, qv, qa = (torch.from_numpy(value)[None].to(device) for value in (qpos, qvel, qacc))
    mass = mass_matrix_npu(qp, topology).cpu().numpy()[0]
    fk = batched_fk_npu(qp, topology).cpu().numpy()[0]
    jacp, jacr = jacobian_npu(qp, topology)
    rnea = rnea_npu(qp, qv, qa, topology).cpu().numpy()[0]
    ref_jacp, ref_jacr = jacobian_mujoco(model, body_ids, qpos[None])
    result = {
        "device": device,
        "scope": "operator parity on golden native reset state; not full NPU dynamics",
        "model": _model_summary(model),
        "operators": {},
    }
    for name, actual, reference in (
        ("fk", fk, batched_fk_mujoco(model, body_ids, qpos[None])[0]),
        ("mass_matrix", mass, mass_matrix_mujoco(model, qpos[None])[0]),
        ("jacobian_linear", jacp.cpu().numpy()[0], ref_jacp[0]),
        ("jacobian_angular", jacr.cpu().numpy()[0], ref_jacr[0]),
        ("rnea", rnea, rnea_mujoco(model, qpos[None], qvel[None], qacc[None])[0]),
    ):
        result["operators"][name] = _metric(name, actual, reference, atol, rtol)
    result["pass"] = all(row["pass"] for row in result["operators"].values())
    _write(out / "operator_reset_parity.json", result)
    return result


def _model_summary(model) -> dict:
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "timestep": float(model.opt.timestep),
        "integrator": int(model.opt.integrator),
        "gravity": [float(value) for value in model.opt.gravity],
        "armature": sorted({float(value) for value in model.dof_armature}),
        "actuator_gainprm": sorted({float(value) for value in model.actuator_gainprm[:, 0]}),
        "actuator_biasprm": sorted({float(value) for value in model.actuator_biasprm[:, 1:3].ravel()}),
    }


def run_operator_trajectory_replay(
    golden: Path,
    official: Path,
    device: str,
    out: Path,
    seeds: list[int],
    atol: float,
    rtol: float,
) -> dict:
    import mujoco
    from q1_ascend.envs.q1_model import build_q1_model
    from q1_ascend.physics.dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
    from q1_ascend.physics.operators import batched_fk_npu
    from q1_ascend.physics.reference import (
        batched_fk_mujoco,
        jacobian_mujoco,
        mass_matrix_mujoco,
        rnea_mujoco,
    )
    from q1_ascend.physics.topology import Q1Topology

    if not device.startswith("npu") or not torch.npu.is_available():
        raise RuntimeError("非 reset 算子回放必须使用可用 NPU，禁止 CPU fallback")
    xml = official / "src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
    model = build_q1_model(str(xml))
    terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
    topology = Q1Topology.from_model(model, body_ids)
    frames = (0, 1, 2, 9, 19, 49, 99, 199, 499)
    states = []
    sources = []
    for seed in seeds:
        reference_dir = golden / "dynamics" / f"seed_{seed}"
        for mode in ("zero", "script", "policy"):
            path = reference_dir / f"{mode}_native_mujoco_500.npz"
            with np.load(path, allow_pickle=False) as archive:
                for frame in frames:
                    states.append(
                        tuple(
                            np.asarray(archive[name][frame, 0], dtype=np.float32)
                            for name in ("qpos", "qvel", "qacc")
                        )
                    )
                    sources.append({"seed": seed, "mode": mode, "frame": frame, "source": path.name})
    qpos, qvel, qacc = (np.stack([state[index] for state in states]) for index in range(3))
    qp, qv, qa = (torch.from_numpy(value).to(device) for value in (qpos, qvel, qacc))
    mass = mass_matrix_npu(qp, topology).cpu().numpy()
    fk = batched_fk_npu(qp, topology).cpu().numpy()
    jacp, jacr = jacobian_npu(qp, topology)
    rnea = rnea_npu(qp, qv, qa, topology).cpu().numpy()
    ref_jacp, ref_jacr = jacobian_mujoco(model, body_ids, qpos)
    actual = {
        "fk": fk,
        "mass_matrix": mass,
        "jacobian_linear": jacp.cpu().numpy(),
        "jacobian_angular": jacr.cpu().numpy(),
        "rnea": rnea,
    }
    expected = {
        "fk": batched_fk_mujoco(model, body_ids, qpos),
        "mass_matrix": mass_matrix_mujoco(model, qpos),
        "jacobian_linear": ref_jacp,
        "jacobian_angular": ref_jacr,
        "rnea": rnea_mujoco(model, qpos, qvel, qacc),
    }
    rows = {}
    for name, value in actual.items():
        rows[name] = _metric(name, value, expected[name], atol, rtol)
    candidate_dir = out / "operator_trajectory"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        candidate_dir / "inputs.npz",
        qpos=qpos,
        qvel=qvel,
        qacc=qacc,
        source=np.asarray(json.dumps(sources)),
    )
    np.savez_compressed(candidate_dir / "outputs.npz", **actual)
    result = {
        "device": device,
        "scope": "NPU operator parity on non-reset native trajectory states",
        "model": _model_summary(model),
        "frames": list(frames),
        "samples": len(states),
        "sources": sources,
        "operators": rows,
        "pass": all(row["pass"] for row in rows.values()),
    }
    _write(out / "operator_trajectory_parity.json", result)
    return result


def run_dynamics_replay(golden: Path, official: Path, out: Path, seeds: list[int], atol: float, rtol: float) -> dict:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(official.parent / "mjlab/src"))
    from benchmark.gpu_precision import run_dynamics_backend, setup_stack

    setup_stack(official, repo)
    motion = official / "src/assets/motions/q1/q1_getUp.npz"
    result: dict = {
        "physics_backend": "warp_cpu",
        "policy_device": "not_used_actions_are_replayed",
        "npu_dynamics_claim": False,
        "seeds": {},
    }
    for seed in seeds:
        reference_dir = golden / "dynamics" / f"seed_{seed}"
        candidate_dir = out / "dynamics" / f"seed_{seed}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        rows = {}
        for mode in ("zero", "script", "policy"):
            with np.load(reference_dir / f"{mode}_actions.npz", allow_pickle=False) as archive:
                actions = archive["actions"]
            data = run_dynamics_backend(official, str(motion), seed, "warp_cpu", actions, candidate_dir)
            for steps in (20, 100, 500):
                candidate = candidate_dir / f"{mode}_npu_{steps}.npz"
                np.savez_compressed(candidate, **{key: value[:steps] for key, value in data.items() if key != "frozen_steps"})
                comparison = compare_file(reference_dir / f"{mode}_warp_cpu_{steps}.npz", candidate, atol, rtol)
                rows[f"{mode}/{steps}"] = {
                    "pass": comparison["pass"],
                    "failed": comparison["failed"],
                    "missing": comparison["missing"],
                    "max_abs": max((item.get("max_abs", 0.0) or 0.0) for item in comparison["arrays"].values()),
                }
            rows[f"{mode}/frozen_steps"] = int(data["frozen_steps"][0])
        result["seeds"][str(seed)] = rows
        _write(out / "dynamics_summary.json", result)
    result["pass"] = all(
        row["pass"] for rows in result["seeds"].values() for name, row in rows.items() if not name.endswith("frozen_steps")
    )
    result["max_abs"] = max(
        row["max_abs"] for rows in result["seeds"].values() for name, row in rows.items() if not name.endswith("frozen_steps")
    )
    result["frozen_steps_total"] = sum(
        row for rows in result["seeds"].values() for name, row in rows.items() if name.endswith("frozen_steps")
    )
    _write(out / "dynamics_summary.json", result)
    return result


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=repo / "reports/gpu_precision_replay_2026-12-24")
    parser.add_argument("--checkpoint", type=Path, default=repo.parent / "primebot_rl_mjlab/logs/rsl_rl/q1_tracking/2026-10-10_17-46-17/model_30000.pt")
    parser.add_argument("--official", type=Path, default=repo.parent / "primebot_rl_mjlab")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path, default=repo / "reports/npu_precision_replay_2026-12-24")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 123, 2026])
    parser.add_argument("--skip-dynamics", action="store_true")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()
    for name in ("golden", "checkpoint", "official", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    policy = run_policy_replay(args.golden, args.checkpoint, args.device, args.output, args.atol, args.rtol)
    operators = run_operator_replay(args.golden, args.official, args.device, args.output, args.atol, args.rtol)
    trajectory_operators = run_operator_trajectory_replay(
        args.golden, args.official, args.device, args.output, args.seeds, args.atol, args.rtol
    )
    dynamics = None if args.skip_dynamics else run_dynamics_replay(
        args.golden, args.official, args.output, args.seeds, args.atol, args.rtol
    )
    summary = {
        "golden": str(args.golden),
        "device": args.device,
        "policy_ppo_onnx_pass": policy["pass"],
        "npu_operator_reset_pass": operators["pass"],
        "npu_operator_trajectory_pass": trajectory_operators["pass"],
        "dynamics_warp_cpu_replay_pass": None if dynamics is None else dynamics["pass"],
        "npu_dynamics_pass": None,
        "scope": "NPU policy/PPO, reset operators and non-reset trajectory operators; dynamics is a Warp CPU replay harness, not NPU physics",
    }
    _write(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not policy["pass"] or not operators["pass"] or not trajectory_operators["pass"] or dynamics is not None and not dynamics["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
