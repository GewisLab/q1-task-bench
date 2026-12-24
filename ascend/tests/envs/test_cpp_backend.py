import numpy as np
import pytest
from q1_ascend.envs.tracking_env import Q1TrackingEnv

pytestmark = pytest.mark.integration


def _assert_step_equal(left, right):
    obs_l, rew_l, done_l, info_l = left
    obs_r, rew_r, done_r, info_r = right
    np.testing.assert_array_equal(obs_l, obs_r)
    np.testing.assert_array_equal(rew_l, rew_r)
    np.testing.assert_array_equal(done_l, done_r)
    np.testing.assert_array_equal(info_l["time_outs"], info_r["time_outs"])
    for name in info_l["terms"]:
        np.testing.assert_array_equal(info_l["terms"][name], info_r["terms"][name])


def test_cpp_backend_matches_python_without_randomization():
    options = {
        "nenv": 4,
        "seed": 3,
        "joint_noise": 0,
        "start_mode": "start",
        "obs_noise": False,
        "act_delay_max": 0,
        "auto_reset": False,
    }
    python = Q1TrackingEnv(**options)
    cpp = Q1TrackingEnv(**options, physics_backend="cpp", cpp_threads=4)
    try:
        rng = np.random.default_rng(0)
        for _ in range(20):
            actions = (rng.standard_normal((4, 22)) * 0.1).astype(np.float32)
            _assert_step_equal(python.step(actions), cpp.step(actions))
            for left, right in zip(python.datas, cpp.datas, strict=True):
                np.testing.assert_array_equal(left.qpos, right.qpos)
                np.testing.assert_array_equal(left.qvel, right.qvel)
    finally:
        python.close()
        cpp.close()


def test_cpp_backend_matches_python_with_noise_delay_and_reset():
    options = {
        "nenv": 8,
        "seed": 11,
        "joint_noise": 0,
        "start_mode": "start",
        "obs_noise": True,
        "act_delay_max": 10,
        "auto_reset": True,
    }
    python = Q1TrackingEnv(**options)
    cpp = Q1TrackingEnv(**options, physics_backend="cpp", cpp_threads=4)
    try:
        rng = np.random.default_rng(1)
        for _ in range(30):
            actions = (rng.standard_normal((8, 22)) * 0.1).astype(np.float32)
            _assert_step_equal(python.step(actions), cpp.step(actions))
    finally:
        python.close()
        cpp.close()
