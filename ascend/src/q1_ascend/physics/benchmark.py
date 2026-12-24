"""Benchmark Q1 physics operator prototypes against Native MuJoCo."""

from __future__ import annotations

import time

import numpy as np
import torch

from ..envs.tracking_env import Q1TrackingEnv
from ..hardware import compatibility_record
from .operators import (
    Q1_NV,
    Q1Topology,
    batched_fk_cpu,
    batched_fk_mujoco,
    batched_fk_npu,
    explicit_integrate_positions_cpu,
    explicit_integrate_positions_npu,
)


def _time_cpu(function, iterations: int) -> float:
    function()
    started = time.perf_counter()
    for _ in range(iterations):
        function()
    return (time.perf_counter() - started) * 1000.0 / iterations


def _time_npu(function, iterations: int) -> float:
    function()
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        function()
    torch.npu.synchronize()
    return (time.perf_counter() - started) * 1000.0 / iterations


def run_benchmark(iterations: int = 40) -> dict:
    import mujoco

    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0, start_mode="start")
    try:
        model = env.model
        body_ids = tuple(env.all_body_ids)
        topology = Q1Topology.from_model(model, body_ids)
        rng = np.random.default_rng(0)
        results = {
            "schema": "q1-physics-benchmark-v1",
            "hardware": compatibility_record("npu:0"),
            "method": "wall time; NPU synchronized after warmup and after the timed launch batch",
            "operators": {},
            "end_to_end": {
                "status": "not_integrated",
                "speedup_claimed": False,
                "reason": "FK/integration prototypes are not yet in Q1TrackingEnv.step",
            },
        }
        for n in (64, 256, 1024, 4096):
            qpos = np.repeat(env.default_qpos[None], n, axis=0).astype(np.float32)
            qpos[:, :3] = rng.normal(size=(n, 3))
            quat = rng.normal(size=(n, 4))
            quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
            qpos[:, 3:7] = quat
            qpos[:, 7:] += rng.normal(scale=0.1, size=(n, 22))
            qvel = rng.normal(scale=0.1, size=(n, Q1_NV)).astype(np.float32)
            npu_qpos = torch.from_numpy(qpos).to("npu:0")
            npu_qvel = torch.from_numpy(qvel).to("npu:0")

            fk_expected = batched_fk_mujoco(model, body_ids, qpos[:64])
            fk_npu = batched_fk_npu(npu_qpos[:64], topology).cpu().numpy()
            torch.npu.synchronize()
            fk_position_error = float(
                np.abs(fk_npu[..., :3] - fk_expected[..., :3]).max()
            )
            fk_quaternion_error = float(
                np.abs(fk_npu[..., 3:] - fk_expected[..., 3:]).max()
            )

            integ_expected = qpos[:64].astype(np.float64).copy()
            for i in range(64):
                mujoco.mj_integratePos(
                    model, integ_expected[i], qvel[i].astype(np.float64), 0.002
                )

            def mujoco_integrate_loop(qpos=qpos, qvel=qvel, n=n):
                loop = qpos.astype(np.float64).copy()
                for i in range(n):
                    mujoco.mj_integratePos(
                        model, loop[i], qvel[i].astype(np.float64), 0.002
                    )
                return loop

            integ_npu = (
                explicit_integrate_positions_npu(npu_qpos[:64], npu_qvel[:64], 0.002)
                .cpu()
                .numpy()
            )
            torch.npu.synchronize()
            integ_error = float(np.abs(integ_npu - integ_expected).max())

            iters = max(5, iterations // max(1, n // 64))
            results["operators"][str(n)] = {
                "batched_fk": {
                    "iterations": iters,
                    "position_max_abs_error_vs_mujoco": fk_position_error,
                    "quaternion_max_abs_error_vs_mujoco": fk_quaternion_error,
                    "cpu_numpy_ms": _time_cpu(
                        lambda qpos=qpos: batched_fk_cpu(qpos, topology), iters
                    ),
                    "mujoco_loop_ms": _time_cpu(
                        lambda qpos=qpos: batched_fk_mujoco(model, body_ids, qpos),
                        iters,
                    ),
                    "npu_ms": _time_npu(
                        lambda qpos=npu_qpos: batched_fk_npu(qpos, topology), iters
                    ),
                },
                "explicit_integration": {
                    "iterations": iters,
                    "max_abs_error_vs_mj_integratePos": integ_error,
                    "cpu_numpy_ms": _time_cpu(
                        lambda qpos=qpos, qvel=qvel: explicit_integrate_positions_cpu(
                            qpos, qvel, 0.002
                        ),
                        iters,
                    ),
                    "mujoco_loop_ms": _time_cpu(mujoco_integrate_loop, iters),
                    "npu_ms": _time_npu(
                        lambda qpos=npu_qpos, qvel=npu_qvel: (
                            explicit_integrate_positions_npu(qpos, qvel, 0.002)
                        ),
                        iters,
                    ),
                },
            }
        return results
    finally:
        env.close()
