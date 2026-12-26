import numpy as np
import pytest
import torch

pytest.importorskip("mjlab")
pytest.importorskip("mujoco_warp")

from q1_ascend.envs.mjlab_env import MjlabVecEnv

pytestmark = pytest.mark.integration


def test_mjlab_rejects_invalid_num_envs():
    with pytest.raises(ValueError, match="num_envs"):
        MjlabVecEnv(num_envs=0, device="cpu")
    with pytest.raises(ValueError, match="num_envs"):
        MjlabVecEnv(num_envs=-1, device="cpu")


def test_mjlab_tensor_api_avoids_host_transfer(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    env = MjlabVecEnv(
        num_envs=1,
        device="cpu",
        seed=0,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
    )
    try:
        before = env.boundary_metrics.copy()
        obs = env.reset_tensor()
        assert isinstance(obs, torch.Tensor) and obs.shape == (1, 119)
        env.step_tensor(np.zeros((1, 22), dtype=np.float32))
        assert env.boundary_metrics == before
        env.reset()
        assert env.boundary_metrics["host_transfers"] == before["host_transfers"] + 1
        assert env.boundary_metrics["host_bytes"] > before["host_bytes"]
    finally:
        env.close()


def test_mjlab_cpu_backend_smoke(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    env = MjlabVecEnv(
        num_envs=1,
        device="cpu",
        seed=0,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
    )
    try:
        obs = env.reset()
        assert obs.shape == (1, 119)
        obs, rewards, dones, info = env.step(np.zeros((1, 22), dtype=np.float32))
        assert obs.shape == (1, 119)
        assert rewards.shape == (1,)
        assert dones.shape == (1,)
        assert info["time_outs"].shape == (1,)
        manager = env._raw.reward_manager
        for index, name in enumerate(manager._term_names):
            weight = float(manager._term_cfgs[index].weight)
            expected = float(manager._step_reward[:, index].mean()) / weight if weight else float(manager._step_reward[:, index].mean())
            assert info["terms"][name] == expected
        assert set(env.quality_metrics()) == {
            "mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error"
        }
    finally:
        env.close()
