import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.kernels.ppo_ops import (
    HAS_TRITON,
    apply_timeout_bootstrap,
    gae_advantages,
    gae_torch,
)


def _inputs(device: str):
    generator = torch.Generator(device="cpu").manual_seed(3)
    rewards = torch.randn(5, 8, generator=generator).to(device)
    dones = (torch.rand(5, 8, generator=generator) < 0.2).float().to(device)
    values = torch.randn(5, 8, generator=generator).to(device)
    last_value = torch.randn(8, generator=generator).to(device)
    return rewards, dones, values, last_value


def test_timeout_bootstrap_matches_rsl_rl_formula():
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.5, 1.5, 2.5])
    time_outs = torch.tensor([0.0, 1.0, 0.0])
    actual = apply_timeout_bootstrap(rewards, values, time_outs, 0.99)
    expected = torch.tensor([1.0, 2.0 + 0.99 * 1.5, 3.0])
    torch.testing.assert_close(actual, expected)


def test_gae_triton_backend_is_strict_on_cpu():
    inputs = _inputs("cpu")
    with pytest.raises(RuntimeError, match="Triton GAE"):
        gae_advantages(*inputs, 0.99, 0.95, backend="triton")


def test_gae_torch_reference():
    inputs = _inputs("cpu")
    expected = gae_torch(*inputs, 0.99, 0.95)
    actual = gae_advantages(*inputs, 0.99, 0.95, backend="torch")
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.npu
def test_gae_triton_matches_torch_on_npu():
    if not HAS_TRITON:
        pytest.skip("Triton Ascend unavailable")
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        pytest.skip("NPU unavailable")
    inputs = _inputs("npu:0")
    expected = gae_torch(*inputs, 0.99, 0.95)
    actual = gae_advantages(*inputs, 0.99, 0.95, backend="triton")
    torch.npu.synchronize()
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=2e-6)


def test_gae_auto_falls_back_on_cpu():
    inputs = _inputs("cpu")
    expected = gae_torch(*inputs, 0.99, 0.95)
    actual = gae_advantages(*inputs, 0.99, 0.95, backend="auto")
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
