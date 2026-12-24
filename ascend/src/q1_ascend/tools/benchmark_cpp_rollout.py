"""Benchmark the real C++/OpenMP MuJoCo step loop against Python."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.rollout import step_batch_cpp


def _python_step(env, actions, steps: int = 10) -> None:
    for i, data in enumerate(env.datas):
        target = env.default_joint + actions[i] * 0.25
        for _ in range(steps):
            data.ctrl.fill(0.0)
            data.ctrl[env.pos_act_ids] = target
            mujoco.mj_step(env.model, data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="reports/cpp_rollout_benchmark.json")
    args = parser.parse_args()
    options = {
        "seed": 3,
        "joint_noise": 0,
        "start_mode": "start",
        "obs_noise": False,
        "act_delay_max": 0,
        "auto_reset": False,
    }
    rng = np.random.default_rng(0)
    actions = (rng.standard_normal((args.num_envs, 22)) * 0.1).astype(np.float32)
    result = {
        "schema": "q1-cpp-rollout-benchmark-v1",
        "config": vars(args),
        "note": "physics-only mj_step loop; not an end-to-end environment benchmark",
        "modes": {},
    }

    python_env = Q1TrackingEnv(nenv=args.num_envs, **options)
    try:
        _python_step(python_env, actions, args.steps)
        samples = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            _python_step(python_env, actions, args.steps)
            samples.append(args.num_envs / (time.perf_counter() - started))
        result["modes"]["python"] = {
            "samples_control_steps_per_s": samples,
            "median_control_steps_per_s": float(np.median(samples)),
        }
    finally:
        python_env.close()

    for threads in (1, 2, 4, 8):
        cpp_env = Q1TrackingEnv(nenv=args.num_envs, **options)
        try:
            step_batch_cpp(
                cpp_env.model,
                cpp_env.datas,
                actions,
                cpp_env.pos_act_ids,
                cpp_env.default_joint,
                np.asarray(cpp_env.all_body_ids),
                steps=args.steps,
                threads=threads,
            )
            samples = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                step_batch_cpp(
                    cpp_env.model,
                    cpp_env.datas,
                    actions,
                    cpp_env.pos_act_ids,
                    cpp_env.default_joint,
                    np.asarray(cpp_env.all_body_ids),
                    steps=args.steps,
                    threads=threads,
                )
                samples.append(args.num_envs / (time.perf_counter() - started))
            result["modes"][f"cpp_{threads}_threads"] = {
                "samples_control_steps_per_s": samples,
                "median_control_steps_per_s": float(np.median(samples)),
            }
        finally:
            cpp_env.close()

    baseline = result["modes"]["python"]["median_control_steps_per_s"]
    for mode in result["modes"].values():
        mode["speedup_vs_python"] = mode["median_control_steps_per_s"] / baseline
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
