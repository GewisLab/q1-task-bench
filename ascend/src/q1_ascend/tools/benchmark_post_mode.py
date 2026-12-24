"""A/B benchmark worker-local versus main-process NPU postprocessing."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from q1_ascend.envs.vec_env import MultiProcessVecEnv


def _measure(post_mode: str, num_envs: int, num_workers: int, steps: int, repeats: int):
    devices = (
        [f"npu:{rank % 2}" for rank in range(num_workers)]
        if post_mode == "worker"
        else ["npu:0"]
    )
    env = MultiProcessVecEnv(
        num_envs=num_envs,
        num_workers=num_workers,
        seed=42,
        obs_noise=False,
        act_delay_max=0,
        start_mode="start",
        post_devices=devices,
        post_mode=post_mode,
    )
    try:
        env.reset()
        rng = np.random.default_rng(0)
        actions = (rng.standard_normal((num_envs, 22)) * 0.1).astype(np.float32)
        for _ in range(3):
            env.step(actions)
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            for _ in range(steps):
                env.step(actions)
            samples.append(num_envs * steps / (time.perf_counter() - started))
        return samples
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="reports/post_mode_benchmark.json")
    args = parser.parse_args()
    result = {"schema": "q1-post-mode-benchmark-v1", "config": vars(args), "modes": {}}
    for mode in ("worker", "main"):
        samples = _measure(
            mode, args.num_envs, args.num_workers, args.steps, args.repeats
        )
        result["modes"][mode] = {
            "samples_env_steps_per_s": samples,
            "median_env_steps_per_s": float(np.median(samples)),
        }
    worker = result["modes"]["worker"]["median_env_steps_per_s"]
    main = result["modes"]["main"]["median_env_steps_per_s"]
    result["main_over_worker"] = main / worker
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
