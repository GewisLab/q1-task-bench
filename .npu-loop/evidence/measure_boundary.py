"""Measure MjlabVecEnv tensor/numpy device-boundary transfers."""

from __future__ import annotations

import contextlib
import json
import sys

import numpy as np
from q1_ascend.envs.mjlab_env import MjlabVecEnv


def main() -> None:
    with contextlib.redirect_stdout(sys.stderr):
        env = MjlabVecEnv(
            num_envs=1,
            device="cpu",
            seed=0,
            start_mode="start",
            obs_noise=False,
            act_delay_max=0,
            disable_events=True,
        )
        before = env.boundary_metrics.copy()
        env.reset_tensor()
        env.step_tensor(np.zeros((1, 22), dtype=np.float32))
        tensor = env.boundary_metrics.copy()
        env.reset()
        env.step(np.zeros((1, 22), dtype=np.float32))
        numpy = env.boundary_metrics.copy()
        env.close()
    print(
        json.dumps(
            {
                "tensor_api": tensor,
                "numpy_api": numpy,
                "tensor_delta": {key: tensor[key] - before[key] for key in before},
                "numpy_delta": {key: numpy[key] - tensor[key] for key in before},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
