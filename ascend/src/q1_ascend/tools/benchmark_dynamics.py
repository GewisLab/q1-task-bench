"""Benchmark NPU rigid-body dynamics against MuJoCo CPU references."""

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
    function()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    torch.npu.synchronize()
    return (time.perf_counter() - started) * 1000 / repeats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/dynamics_benchmark.json")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0, start_mode="start")
    try:
        topology = Q1Topology.from_model(env.model, tuple(env.all_body_ids))
        rng = np.random.default_rng(0)
        result = {"schema": "q1-dynamics-benchmark-v1", "operators": {}}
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
            item = {}
            item["mass_matrix"] = {
                "mujoco_ms": _time_cpu(
                    lambda qpos=qpos: mass_matrix_mujoco(env.model, qpos), args.repeats
                ),
                "npu_ms": _time_npu(
                    lambda qp=qp: mass_matrix_npu(qp, topology), args.repeats
                ),
            }
            item["jacobian"] = {
                "mujoco_ms": _time_cpu(
                    lambda qpos=qpos: jacobian_mujoco(
                        env.model, tuple(env.all_body_ids), qpos
                    ),
                    args.repeats,
                ),
                "npu_ms": _time_npu(
                    lambda qp=qp: jacobian_npu(qp, topology), args.repeats
                ),
            }
            item["rnea"] = {
                "mujoco_ms": _time_cpu(
                    lambda qpos=qpos, qvel=qvel, qacc=qacc: rnea_mujoco(
                        env.model, qpos, qvel, qacc
                    ),
                    args.repeats,
                ),
                "npu_ms": _time_npu(
                    lambda qp=qp, qv=qv, qa=qa: rnea_npu(qp, qv, qa, topology),
                    args.repeats,
                ),
            }
            for values in item.values():
                values["speedup"] = values["mujoco_ms"] / values["npu_ms"]
            result["operators"][str(n)] = item
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
