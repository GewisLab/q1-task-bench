"""CPU 与 NPU 的策略前向、PPO loss、梯度和参数更新对账。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from q1_ascend.contracts import ACT_DIM, OBS_DIM
from q1_ascend.training.ppo import ActorCritic, PPOConfig, ppo_loss


def _batch(device: str, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    obs = torch.randn(256, OBS_DIM, generator=generator).to(device)
    actions = torch.randn(256, ACT_DIM, generator=generator).to(device) * 0.1
    old_logp = torch.randn(256, generator=generator).to(device) * 0.1
    advantages = torch.randn(256, generator=generator).to(device)
    returns = torch.randn(256, generator=generator).to(device)
    old_values = torch.randn(256, generator=generator).to(device)
    return obs, actions, old_logp, advantages, returns, old_values


def _scaled_max(official: torch.Tensor, actual: torch.Tensor, atol: float, rtol: float) -> float:
    official = official.detach().cpu()
    actual = actual.detach().cpu()
    return float(((official - actual).abs() / (atol + rtol * official.abs())).max())


def run_parity(
    device: str = "npu:0",
    atol: float = 2e-6,
    rtol: float = 1e-4,
    param_atol: float = 1e-4,
    param_rtol: float = 1e-3,
) -> dict:
    cpu_net = ActorCritic(OBS_DIM, ACT_DIM)
    npu_net = ActorCritic(OBS_DIM, ACT_DIM)
    npu_net.load_state_dict(cpu_net.state_dict())
    npu_net = npu_net.to(device)
    cpu_opt = torch.optim.Adam(cpu_net.parameters(), lr=1e-3)
    npu_opt = torch.optim.Adam(npu_net.parameters(), lr=1e-3)
    cfg = PPOConfig()
    cpu_batch = _batch("cpu")
    npu_batch = tuple(value.to(device) for value in cpu_batch)

    cpu_net_forward = cpu_net(cpu_batch[0])
    npu_net_forward = npu_net(npu_batch[0])
    torch.npu.synchronize()
    forward_actor = float((cpu_net_forward[0].detach() - npu_net_forward[0].detach().cpu()).abs().max())
    forward_critic = float((cpu_net_forward[1].detach() - npu_net_forward[1].detach().cpu()).abs().max())

    cpu_loss, cpu_metrics = ppo_loss(cpu_net, *cpu_batch, cfg)
    npu_loss, npu_metrics = ppo_loss(npu_net, *npu_batch, cfg)
    cpu_opt.zero_grad()
    npu_opt.zero_grad()
    cpu_loss.backward()
    npu_loss.backward()
    grad_max = 0.0
    grad_scaled = 0.0
    for cpu_param, npu_param in zip(cpu_net.parameters(), npu_net.parameters(), strict=True):
        grad_max = max(grad_max, float((cpu_param.grad.detach() - npu_param.grad.detach().cpu()).abs().max()))
        grad_scaled = max(grad_scaled, _scaled_max(cpu_param.grad, npu_param.grad, atol, rtol))
    cpu_opt.step()
    npu_opt.step()
    param_max = 0.0
    param_scaled = 0.0
    for cpu_param, npu_param in zip(cpu_net.parameters(), npu_net.parameters(), strict=True):
        param_max = max(param_max, float((cpu_param.detach() - npu_param.detach().cpu()).abs().max()))
        param_scaled = max(param_scaled, _scaled_max(cpu_param, npu_param, param_atol, param_rtol))

    result = {
        "device": device,
        "forward_actor_max_abs": forward_actor,
        "forward_critic_max_abs": forward_critic,
        "loss_abs": abs(float(cpu_loss.detach()) - float(npu_loss.detach())),
        "gradient_max_abs": grad_max,
        "parameter_max_abs": param_max,
        "metrics": {
            name: abs(float(cpu_metrics[name].detach()) - float(npu_metrics[name].detach()))
            for name in cpu_metrics
        },
        "atol": atol,
        "rtol": rtol,
        "param_atol": param_atol,
        "param_rtol": param_rtol,
        "gradient_max_scaled_error": grad_scaled,
        "parameter_max_scaled_error": param_scaled,
    }
    result["passed"] = max(
        _scaled_max(cpu_net_forward[0], npu_net_forward[0], atol, rtol),
        _scaled_max(cpu_net_forward[1], npu_net_forward[1], atol, rtol),
        _scaled_max(cpu_loss, npu_loss, atol, rtol),
        grad_scaled,
        param_scaled,
        *[_scaled_max(cpu_metrics[name], npu_metrics[name], atol, rtol) for name in cpu_metrics],
    ) <= 1.0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--atol", type=float, default=2e-6)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--param-atol", type=float, default=1e-4)
    parser.add_argument("--param-rtol", type=float, default=1e-3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = run_parity(args.device, args.atol, args.rtol, args.param_atol, args.param_rtol)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
