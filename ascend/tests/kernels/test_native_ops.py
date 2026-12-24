import numpy as np
import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.kernels.native_ops import (
    _random_inputs,
    native_step_ops_cpu,
    native_step_ops_npu,
)
from q1_ascend.kernels.ppo_ops import gae_advantages, gae_torch


@pytest.mark.npu
def test_native_step_ops_triton_matches_cpu():
    if not getattr(torch, "npu", None) or not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    inputs = _random_inputs(16)
    cpu_inputs = {key: value.cpu().numpy() for key, value in inputs.items()}
    cpu_terms, cpu_reward, cpu_obs = native_step_ops_cpu(**cpu_inputs)
    npu_outputs = native_step_ops_npu(inputs)
    torch.npu.synchronize()
    np.testing.assert_allclose(cpu_terms, npu_outputs["terms"].cpu().numpy(), rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(cpu_reward, npu_outputs["reward"].cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(cpu_obs, npu_outputs["obs"].cpu().numpy(), rtol=1e-5, atol=1e-6)


def test_joint_limit_uses_robot_joint_position():
    inputs = _random_inputs(1, device="cpu")
    inputs["joint_pos"].fill_(2.0)
    inputs["robot_joint_pos"].zero_()
    inputs["joint_lower"].fill_(-1.0)
    inputs["joint_upper"].fill_(1.0)
    terms, _, _ = native_step_ops_cpu(**{key: value.numpy() for key, value in inputs.items()})
    assert float(terms[0, 7]) == 0.0
    inputs["robot_joint_pos"].fill_(2.0)
    terms, _, _ = native_step_ops_cpu(**{key: value.numpy() for key, value in inputs.items()})
    assert float(terms[0, 7]) == 22.0
    if getattr(torch, "npu", None) and torch.npu.is_available():
        npu_inputs = {key: value.to("npu:0") for key, value in inputs.items()}
        npu_terms = native_step_ops_npu(npu_inputs)["terms"].cpu().numpy()
        assert float(npu_terms[0, 7]) == 22.0


@pytest.mark.npu
def test_native_env_npu_postprocess_matches_cpu():
    if not getattr(torch, "npu", None) or not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    cpu = Q1TrackingEnv(nenv=4, seed=0, joint_noise=0, start_mode="start", obs_noise=False, act_delay_max=0)
    npu = Q1TrackingEnv(
        nenv=4, seed=0, joint_noise=0, start_mode="start", obs_noise=False,
        act_delay_max=0, post_device="npu:0",
    )
    rng = np.random.default_rng(0)
    try:
        for step in range(3):
            actions = rng.standard_normal((4, 22)).astype(np.float32) * 0.1
            active = np.array([True, step != 1, True, step != 1])
            cpu_obs, cpu_reward, cpu_done, cpu_info = cpu.step(actions, active_mask=active)
            npu_obs, npu_reward, npu_done, npu_info = npu.step(actions, active_mask=active)
            np.testing.assert_allclose(cpu_obs, npu_obs, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(cpu_reward, npu_reward, rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(cpu_done, npu_done)
            for name in cpu_info["terms"]:
                np.testing.assert_allclose(cpu_info["terms"][name], npu_info["terms"][name], rtol=1e-5, atol=1e-5)
    finally:
        cpu.close()
        npu.close()


@pytest.mark.npu
def test_native_env_npu_postprocess_preserves_obs_noise():
    if not getattr(torch, "npu", None) or not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    args = {
        "nenv": 4,
        "seed": 11,
        "joint_noise": 0,
        "start_mode": "start",
        "act_delay_max": 0,
        "obs_noise": True,
    }
    cpu = Q1TrackingEnv(**args)
    npu = Q1TrackingEnv(**args, post_device="npu:0")
    try:
        actions = np.zeros((4, 22), dtype=np.float32)
        cpu_obs, _, _, _ = cpu.step(actions)
        npu_obs, _, _, _ = npu.step(actions)
        np.testing.assert_allclose(cpu_obs, npu_obs, rtol=1e-5, atol=1e-6)
        assert np.max(np.abs(cpu_obs)) > 0
    finally:
        cpu.close()
        npu.close()


@pytest.mark.npu
def test_gae_triton_matches_torch():
    if not getattr(torch, "npu", None) or not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    generator = torch.Generator().manual_seed(0)
    rewards = torch.randn(24, 64, generator=generator).to("npu:0")
    dones = (torch.rand(24, 64, generator=generator) < 0.01).float().to("npu:0")
    values = torch.randn(24, 64, generator=generator).to("npu:0")
    last_value = torch.randn(64, generator=generator).to("npu:0")
    expected = gae_torch(rewards, dones, values, last_value, 0.99, 0.95)
    actual = gae_advantages(rewards, dones, values, last_value, 0.99, 0.95, backend="triton")
    torch.npu.synchronize()
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=2e-6)
