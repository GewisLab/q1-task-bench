import numpy as np
import pytest
from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.rollout import step_batch_cpp

pytestmark = pytest.mark.integration


def _envs():
    options = {
        "seed": 3,
        "joint_noise": 0,
        "start_mode": "start",
        "obs_noise": False,
        "act_delay_max": 0,
        "auto_reset": False,
    }
    return Q1TrackingEnv(nenv=4, **options), Q1TrackingEnv(nenv=4, **options)


def test_cpp_rollout_matches_python_mujoco_exactly():
    cpp, reference = _envs()
    try:
        rng = np.random.default_rng(0)
        for _ in range(3):
            actions = (rng.standard_normal((4, 22)) * 0.1).astype(np.float32)
            reference.step(actions)
            actual = step_batch_cpp(
                cpp.model,
                cpp.datas,
                actions,
                cpp.pos_act_ids,
                cpp.default_joint,
                np.asarray(cpp.all_body_ids),
                steps=10,
                threads=4,
            )
        np.testing.assert_array_equal(
            actual["qpos"], np.stack([data.qpos for data in reference.datas])
        )
        np.testing.assert_array_equal(
            actual["qvel"], np.stack([data.qvel for data in reference.datas])
        )
        np.testing.assert_array_equal(
            actual["xpos"],
            np.stack([data.xpos[cpp.all_body_ids] for data in reference.datas]),
        )
        np.testing.assert_array_equal(
            actual["xquat"],
            np.stack([data.xquat[cpp.all_body_ids] for data in reference.datas]),
        )
    finally:
        cpp.close()
        reference.close()


def test_cpp_rollout_rejects_invalid_actions():
    cpp, _ = _envs()
    try:
        with pytest.raises(ValueError, match="actions"):
            step_batch_cpp(
                cpp.model,
                cpp.datas,
                np.zeros((3, 22), dtype=np.float32),
                cpp.pos_act_ids,
                cpp.default_joint,
                np.asarray(cpp.all_body_ids),
                steps=10,
                threads=2,
            )
    finally:
        cpp.close()


def test_cpp_rollout_rejects_out_of_range_indices():
    cpp, _ = _envs()
    try:
        actions = np.zeros((4, 22), dtype=np.float32)
        with pytest.raises(ValueError, match="body_ids"):
            step_batch_cpp(
                cpp.model,
                cpp.datas,
                actions,
                cpp.pos_act_ids,
                cpp.default_joint,
                np.array([1_000_000]),
                steps=10,
                threads=2,
            )
        with pytest.raises(ValueError, match="pos_act_ids"):
            step_batch_cpp(
                cpp.model,
                cpp.datas,
                actions,
                np.full(22, 1_000_000, dtype=np.int32),
                cpp.default_joint,
                np.asarray(cpp.all_body_ids),
                steps=10,
                threads=2,
            )
    finally:
        cpp.close()
