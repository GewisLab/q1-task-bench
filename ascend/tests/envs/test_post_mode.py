import numpy as np
import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.envs.vec_env import MultiProcessVecEnv

pytestmark = pytest.mark.npu


def _rollout(post_mode: str, obs_noise: bool):
    env = MultiProcessVecEnv(
        num_envs=8,
        num_workers=2,
        seed=7,
        obs_noise=obs_noise,
        act_delay_max=0,
        start_mode="start",
        post_devices=["npu:0", "npu:0"] if post_mode == "worker" else ["npu:0"],
        post_mode=post_mode,
    )
    try:
        env.reset()
        rng = np.random.default_rng(9)
        records = []
        for _ in range(4):
            actions = (rng.standard_normal((8, 22)) * 0.1).astype(np.float32)
            obs, rewards, dones, info = env.step(actions)
            records.append((obs, rewards, dones, info["time_outs"], info["terms"]))
        return records
    finally:
        env.close()


@pytest.mark.parametrize("obs_noise", [False, True])
def test_main_postprocess_matches_worker(obs_noise):
    if not getattr(torch, "npu", None) or not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    worker = _rollout("worker", obs_noise)
    main = _rollout("main", obs_noise)
    for left, right in zip(worker, main, strict=True):
        np.testing.assert_allclose(left[0], right[0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(left[1], right[1], rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(left[2], right[2])
        np.testing.assert_array_equal(left[3], right[3])
        for name in left[4]:
            np.testing.assert_allclose(
                left[4][name], right[4][name], rtol=1e-5, atol=1e-5
            )
