"""多进程 VecEnv 的切片隔离、奖励、观测与 timeout 冒烟测试。"""

import numpy as np
import pytest
from q1_ascend.envs.tracking_env import OBS_DIM
from q1_ascend.envs.vec_env import MultiProcessVecEnv

pytestmark = pytest.mark.integration


def test_vec_env_smoke():
    num_envs, num_workers = 16, 4
    nenv = num_envs // num_workers
    env = MultiProcessVecEnv(num_envs=num_envs, num_workers=num_workers, seed=0)
    try:
        obs = env.reset()
        assert obs.shape == (num_envs, OBS_DIM)
        rng = np.random.default_rng(0)
        actions = (rng.standard_normal((num_envs, 22)) * 0.3).astype(np.float32)
        obs2, rewards, _dones, info = env.step(actions)
        assert int((np.abs(obs2).sum(1) > 0).sum()) == num_envs
        assert abs(float(rewards.mean())) > 1e-3
        assert float(obs2.std(0).mean()) > 1e-6
        assert info["time_outs"].shape == (num_envs,)
        segment_means = [float(rewards[i * nenv:(i + 1) * nenv].mean()) for i in range(num_workers)]
        assert all(abs(value) > 1e-6 for value in segment_means)
    finally:
        env.close()


def test_vec_env_rejects_missing_motion_before_spawn(tmp_path):
    with pytest.raises(FileNotFoundError):
        MultiProcessVecEnv(
            num_envs=2,
            num_workers=1,
            motion_file=str(tmp_path / "missing.npz"),
        )


def test_vec_env_rejects_malformed_motion_before_spawn(tmp_path):
    motion = tmp_path / "bad.npz"
    motion.write_text("not an npz")
    with pytest.raises(ValueError):
        MultiProcessVecEnv(num_envs=2, num_workers=1, motion_file=str(motion))


def test_vec_env_rejects_scalar_fps_before_shared_memory(tmp_path, monkeypatch):
    motion = tmp_path / "scalar_fps.npz"
    frames = 2
    np.savez(
        motion,
        fps=np.array(50.0),
        joint_pos=np.zeros((frames, 22)),
        joint_vel=np.zeros((frames, 22)),
        body_pos_w=np.zeros((frames, 26, 3)),
        body_quat_w=np.zeros((frames, 26, 4)),
        body_lin_vel_w=np.zeros((frames, 26, 3)),
        body_ang_vel_w=np.zeros((frames, 26, 3)),
    )

    def unexpected_shared_memory(*args, **kwargs):
        raise AssertionError("invalid motion must fail before SharedMemory")

    monkeypatch.setattr(
        "q1_ascend.envs.vec_env.shared_memory.SharedMemory",
        unexpected_shared_memory,
    )
    with pytest.raises(ValueError, match="fps"):
        MultiProcessVecEnv(num_envs=2, num_workers=1, motion_file=str(motion))


if __name__ == "__main__":
    test_vec_env_smoke()
