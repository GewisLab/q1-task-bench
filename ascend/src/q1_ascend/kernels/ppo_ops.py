"""PPO 数值算子：Torch 参考实现与 Ascend Triton 融合实现。"""

from __future__ import annotations

from typing import Literal

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except (ImportError, OSError, RuntimeError):  # pragma: no cover - CPU 环境允许无 Triton
    HAS_TRITON = False


Backend = Literal["auto", "torch", "triton"]


def apply_timeout_bootstrap(
    rewards: torch.Tensor,
    values: torch.Tensor,
    time_outs: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """rsl_rl PPO.process_env_step 的 timeout bootstrap 语义。"""
    return rewards + gamma * values * time_outs


def gae_torch(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """官方 PPO/GAE 语义的 Torch 参考实现。"""
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        last_gae = delta + gamma * lam * non_terminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


if HAS_TRITON:

    @triton.jit
    def _gae_kernel(
        rewards_ptr,
        dones_ptr,
        values_ptr,
        last_value_ptr,
        advantages_ptr,
        returns_ptr,
        gamma: tl.constexpr,
        lam: tl.constexpr,
        T: tl.constexpr,
        N: tl.constexpr,
    ):
        env = tl.program_id(0)
        if env >= N:
            return
        last_gae = 0.0
        for reverse_t in tl.static_range(T):
            t = T - 1 - reverse_t
            offset = t * N + env
            reward = tl.load(rewards_ptr + offset)
            done = tl.load(dones_ptr + offset)
            value = tl.load(values_ptr + offset)
            if t == T - 1:
                next_value = tl.load(last_value_ptr + env)
            else:
                next_value = tl.load(values_ptr + (t + 1) * N + env)
            non_terminal = 1.0 - done
            delta = reward + gamma * next_value * non_terminal - value
            last_gae = delta + gamma * lam * non_terminal * last_gae
            tl.store(advantages_ptr + offset, last_gae)
            tl.store(returns_ptr + offset, last_gae + value)


def _can_use_triton(tensors: tuple[torch.Tensor, ...]) -> bool:
    return (
        HAS_TRITON
        and tensors[0].device.type == "npu"
        and all(t.device == tensors[0].device for t in tensors)
        and all(t.dtype == torch.float32 for t in tensors)
    )


def gae_advantages(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    lam: float,
    backend: Backend = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 GAE；auto 模式在 Triton 不可用时回退 Torch，triton 模式严格失败。"""
    if backend not in ("auto", "torch", "triton"):
        raise ValueError(f"未知 GAE backend: {backend}")
    if backend == "torch":
        return gae_torch(rewards, dones, values, last_value, gamma, lam)
    if not _can_use_triton((rewards, dones, values, last_value)):
        if backend == "triton":
            raise RuntimeError("请求 Triton GAE，但 Triton/NPU/float32 条件不满足")
        return gae_torch(rewards, dones, values, last_value, gamma, lam)

    rewards = rewards.contiguous()
    dones = dones.contiguous()
    values = values.contiguous()
    last_value = last_value.contiguous()
    advantages = torch.empty_like(rewards)
    returns = torch.empty_like(rewards)
    T, N = rewards.shape
    _gae_kernel[(N,)](
        rewards,
        dones,
        values,
        last_value,
        advantages,
        returns,
        gamma,
        lam,
        T,
        N,
    )
    return advantages, returns


def benchmark_gae(
    steps: int = 24,
    num_envs: int = 2304,
    iters: int = 50,
    device: str = "npu:0",
) -> dict[str, float]:
    rng = torch.Generator(device="cpu").manual_seed(0)
    rewards = torch.randn(steps, num_envs, generator=rng, device="cpu").to(device)
    dones = (torch.rand(steps, num_envs, generator=rng) < 0.01).float().to(device)
    values = torch.randn(steps, num_envs, generator=rng, device="cpu").to(device)
    last_value = torch.randn(num_envs, generator=rng, device="cpu").to(device)

    ref_adv, ref_ret = gae_torch(rewards, dones, values, last_value, 0.99, 0.95)
    tri_adv, tri_ret = gae_advantages(rewards, dones, values, last_value, 0.99, 0.95, "triton")
    if device.startswith("npu"):
        torch.npu.synchronize()
    max_adv = float((ref_adv - tri_adv).abs().max())
    max_ret = float((ref_ret - tri_ret).abs().max())

    import time

    torch.npu.synchronize() if device.startswith("npu") else None
    start = time.perf_counter()
    for _ in range(iters):
        gae_torch(rewards, dones, values, last_value, 0.99, 0.95)
    torch.npu.synchronize() if device.startswith("npu") else None
    torch_ms = (time.perf_counter() - start) * 1000 / iters

    start = time.perf_counter()
    for _ in range(iters):
        gae_advantages(rewards, dones, values, last_value, 0.99, 0.95, "triton")
    torch.npu.synchronize() if device.startswith("npu") else None
    triton_ms = (time.perf_counter() - start) * 1000 / iters
    return {
        "max_abs_adv_err": max_adv,
        "max_abs_return_err": max_ret,
        "torch_ms": torch_ms,
        "triton_ms": triton_ms,
        "speedup": torch_ms / triton_ms if triton_ms > 0 else float("nan"),
    }


if __name__ == "__main__":
    print(benchmark_gae())
