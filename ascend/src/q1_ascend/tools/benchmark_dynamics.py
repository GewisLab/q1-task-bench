"""Benchmark and validate NPU rigid-body dynamics against MuJoCo CPU references."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
from q1_ascend.physics.reference import (
    jacobian_mujoco,
    mass_matrix_mujoco,
    rnea_mujoco,
)
from q1_ascend.physics.topology import Q1Topology


def _time_cpu(function, repeats=5):
    function()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - started) * 1000 / repeats


def _time_npu(function, repeats=5):
    torch.npu.synchronize()
    started = time.perf_counter()
    function()
    torch.npu.synchronize()
    cold_ms = (time.perf_counter() - started) * 1000
    for _ in range(2):
        function()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    torch.npu.synchronize()
    return cold_ms, (time.perf_counter() - started) * 1000 / repeats


def _accuracy(actual, expected, atol=1e-5, rtol=1e-2):
    if isinstance(actual, (tuple, list)):
        return [_accuracy(a, b, atol, rtol) for a, b in zip(actual, expected, strict=True)]
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return {"pass": False, "shape_a": list(actual.shape), "shape_b": list(expected.shape)}
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = atol + rtol * np.abs(expected.astype(np.float64))
    return {
        "max_abs": float(diff.max()),
        "max_scaled_error": float((diff / tolerance).max()),
        "failed_elements": int(np.count_nonzero(diff > tolerance)),
        "pass": bool(np.all(diff <= tolerance)),
    }


def _accuracy_pass(value):
    if isinstance(value, list):
        return all(_accuracy_pass(item) for item in value)
    return bool(value["pass"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/dynamics_benchmark.json")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--strict", action="store_true", help="精度失败时返回非零退出码")
    args = parser.parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("benchmark 必须使用可用 NPU，禁止 CPU fallback")
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0, start_mode="start")
    try:
        topology = Q1Topology.from_model(env.model, tuple(env.all_body_ids))
        rng = np.random.default_rng(0)
        result = {
            "schema": "q1-dynamics-benchmark-v2",
            "device": "npu:0",
            "tolerances": {"atol": args.atol, "rtol": args.rtol},
            "operators": {},
        }
        for n in (64, 256, 1024):
            qpos = np.repeat(env.default_qpos[None], n, axis=0)
            qpos[:, :3] = rng.normal(size=(n, 3))
            quat = rng.normal(size=(n, 4))
            quat /= np.linalg.norm(quat, axis=1, keepdims=True)
            qpos[:, 3:7] = quat
            qpos[:, 7:] += rng.normal(scale=0.1, size=(n, 22))
            qvel = rng.normal(scale=0.1, size=(n, 28))
            qacc = rng.normal(scale=0.1, size=(n, 28))
            qp = torch.from_numpy(qpos).float().to("npu:0")
            qv = torch.from_numpy(qvel).float().to("npu:0")
            qa = torch.from_numpy(qacc).float().to("npu:0")
            mass = mass_matrix_npu(qp, topology)
            jacp, jacr = jacobian_npu(qp, topology)
            rnea = rnea_npu(qp, qv, qa, topology)
            torch.npu.synchronize()
            item = {
                "mass_matrix": {
                    "accuracy": _accuracy(
                        mass.cpu().numpy(), mass_matrix_mujoco(env.model, qpos), args.atol, args.rtol
                    ),
                    "mujoco_ms": _time_cpu(
                        lambda qpos=qpos: mass_matrix_mujoco(env.model, qpos), args.repeats
                    ),
                    "function": lambda qp=qp: mass_matrix_npu(qp, topology),
                },
                "jacobian": {
                    "accuracy": _accuracy(
                        (jacp.cpu().numpy(), jacr.cpu().numpy()),
                        jacobian_mujoco(env.model, tuple(env.all_body_ids), qpos),
                        args.atol,
                        args.rtol,
                    ),
                    "mujoco_ms": _time_cpu(
                        lambda qpos=qpos: jacobian_mujoco(
                            env.model, tuple(env.all_body_ids), qpos
                        ),
                        args.repeats,
                    ),
                    "function": lambda qp=qp: jacobian_npu(qp, topology),
                },
                "rnea": {
                    "accuracy": _accuracy(
                        rnea.cpu().numpy(), rnea_mujoco(env.model, qpos, qvel, qacc), args.atol, args.rtol
                    ),
                    "mujoco_ms": _time_cpu(
                        lambda qpos=qpos, qvel=qvel, qacc=qacc: rnea_mujoco(
                            env.model, qpos, qvel, qacc
                        ),
                        args.repeats,
                    ),
                    "function": lambda qp=qp, qv=qv, qa=qa: rnea_npu(qp, qv, qa, topology),
                },
            }
            for values in item.values():
                cold_ms, npu_ms = _time_npu(values.pop("function"), args.repeats)
                values["cold_npu_ms"] = cold_ms
                values["npu_ms"] = npu_ms
                values["speedup"] = values["mujoco_ms"] / npu_ms
                values["envs_per_sec"] = n * 1000 / npu_ms
            result["operators"][str(n)] = item
        result["pass"] = all(
            _accuracy_pass(values["accuracy"])
            for item in result["operators"].values()
            for values in item.values()
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    finally:
        env.close()
    if args.strict and not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
