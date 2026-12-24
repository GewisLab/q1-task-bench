"""环境冒烟测试：维度、奖励范围、终止与重置。"""
import numpy as np
import pytest
from q1_ascend.envs.tracking_env import OBS_DIM, Q1TrackingEnv
from q1_ascend.runtime.evaluation import _quality_metrics


def test_env_smoke():
    env = Q1TrackingEnv(nenv=8, seed=0, joint_noise=0.0, start_mode="start")
    obs, rew, _done, info = env.step(np.zeros((8, env.nu), dtype=np.float32))
    assert obs.shape == (8, OBS_DIM)
    assert np.isfinite(obs).all() and np.isfinite(rew).all()
    assert rew.max() < 10 and rew.min() > -100
    assert "self_collision" in info["terms"]


def test_inactive_envs_freeze_and_match_active_continuation():
    env = Q1TrackingEnv(nenv=3, seed=0, joint_noise=0.0, start_mode="start", auto_reset=False)
    reference = Q1TrackingEnv(nenv=3, seed=0, joint_noise=0.0, start_mode="start", auto_reset=False)
    actions = np.zeros((3, env.nu), dtype=np.float32)
    env.step(actions)
    reference.step(actions)

    frozen_qpos = [data.qpos.copy() for data in env.datas]
    frozen_qvel = [data.qvel.copy() for data in env.datas]
    frozen_t = env.t.copy()
    frozen_last_action = env.last_action.copy()
    active = np.array([True, False, False])
    actions[0] = 0.1
    actions[1:] = 100.0
    obs, rewards, dones, info = env.step(actions, active_mask=active)
    expected_obs, expected_rewards, expected_dones, expected_info = reference.step(actions, active_mask=active)

    np.testing.assert_allclose(obs[0], expected_obs[0], rtol=0, atol=0)
    np.testing.assert_allclose(rewards[0], expected_rewards[0], rtol=0, atol=0)
    np.testing.assert_array_equal(dones[0], expected_dones[0])
    for name in info["terms"]:
        np.testing.assert_allclose(info["terms"][name][0], expected_info["terms"][name][0], rtol=0, atol=0)
    np.testing.assert_array_equal(rewards[~active], 0.0)
    np.testing.assert_array_equal(dones[~active], False)
    for name in info["terms"]:
        np.testing.assert_array_equal(info["terms"][name][~active], 0.0)
    for i in np.nonzero(~active)[0]:
        np.testing.assert_array_equal(env.datas[i].qpos, frozen_qpos[i])
        np.testing.assert_array_equal(env.datas[i].qvel, frozen_qvel[i])
    np.testing.assert_array_equal(env.t[~active], frozen_t[~active])
    np.testing.assert_array_equal(env.last_action[~active], frozen_last_action[~active])

    resumed_obs, resumed_rewards, resumed_dones, _ = env.step(actions)
    reference_obs, reference_rewards, reference_dones, _ = reference.step(actions)
    np.testing.assert_allclose(resumed_obs, reference_obs, rtol=0, atol=0)
    np.testing.assert_allclose(resumed_rewards, reference_rewards, rtol=0, atol=0)
    np.testing.assert_array_equal(resumed_dones, reference_dones)


def test_active_mask_validation_and_noise_isolation():
    env = Q1TrackingEnv(nenv=2, seed=0, joint_noise=0.0, start_mode="start", obs_noise=True)
    noisy = Q1TrackingEnv(nenv=2, seed=0, joint_noise=0.0, start_mode="start", obs_noise=True)
    actions = np.zeros((2, env.nu), dtype=np.float32)
    env.step(actions)
    noisy.step(actions)
    obs, _, _, _ = env.step(actions, active_mask=np.array([True, False]))
    noisy_obs, _, _, _ = noisy.step(actions)
    assert np.isfinite(obs).all()
    np.testing.assert_array_equal(obs[0], noisy_obs[0])
    with pytest.raises(ValueError, match="active_mask"):
        env.step(actions, active_mask=np.array([1, 0]))
    with pytest.raises(ValueError, match="active_mask"):
        env.step(actions, active_mask=np.array([True]))


def test_quality_metrics_are_finite():
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0.0, start_mode="start")
    metrics = _quality_metrics(env, 0)
    assert set(metrics) == {
        "mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error"
    }
    assert all(np.isfinite(value) for value in metrics.values())
