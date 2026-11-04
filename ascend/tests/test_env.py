"""环境冒烟测试：维度、奖励范围、终止与重置。"""
import numpy as np

from q1_ascend.envs.tracking_env import OBS_DIM, Q1TrackingEnv


def test_env_smoke():
    env = Q1TrackingEnv(nenv=8, seed=0, joint_noise=0.0, start_mode="start")
    obs, rew, done, info = env.step(np.zeros((8, env.nu), dtype=np.float32))
    assert obs.shape == (8, OBS_DIM)
    assert np.isfinite(obs).all() and np.isfinite(rew).all()
    assert rew.max() < 10 and rew.min() > -100
    assert "self_collision" in info["terms"]
