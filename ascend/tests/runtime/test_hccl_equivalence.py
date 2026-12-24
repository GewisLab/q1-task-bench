import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.contracts import ACT_DIM, OBS_DIM
from q1_ascend.training.ppo import ActorCritic, PPOConfig, ppo_loss

pytestmark = pytest.mark.npu


def _batch(seed: int, device: str):
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(128, OBS_DIM, generator=generator).to(device),
        torch.randn(128, ACT_DIM, generator=generator).to(device) * 0.1,
        torch.randn(128, generator=generator).to(device) * 0.1,
        torch.randn(128, generator=generator).to(device),
        torch.randn(128, generator=generator).to(device),
        torch.randn(128, generator=generator).to(device),
    )


def _hccl_worker(rank: int, world_size: int, port: int, output: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    import torch.distributed as dist

    dist.init_process_group(backend="hccl")
    torch.npu.set_device(rank)
    device = f"npu:{rank}"
    torch.manual_seed(7)
    net = ActorCritic(OBS_DIM, ACT_DIM).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    batch = _batch(100 + rank, device)
    loss, _ = ppo_loss(net, *batch, PPOConfig())
    optimizer.zero_grad()
    loss.backward()
    for parameter in net.parameters():
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(world_size)
    optimizer.step()
    if rank == 0:
        torch.save(
            {
                "params": [parameter.detach().cpu() for parameter in net.parameters()],
                "loss": float(loss.detach().cpu()),
            },
            output,
        )
    dist.destroy_process_group()


def test_hccl_gradient_average_matches_global_batch(tmp_path, monkeypatch):
    npu = getattr(torch, "npu", None)
    if npu is None or npu.device_count() < 2:
        pytest.skip("requires 2 NPUs")
    monkeypatch.setenv("HCCL_NPU_SOCKET_PORT_RANGE", "26920-27020")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    output = str(tmp_path / "hccl.pt")
    mp.spawn(_hccl_worker, args=(2, port, output), nprocs=2, join=True)
    distributed = torch.load(output, weights_only=False)

    torch.manual_seed(7)
    reference = ActorCritic(OBS_DIM, ACT_DIM).to("npu:0")
    optimizer = torch.optim.Adam(reference.parameters(), lr=1e-3)
    batch_a = _batch(100, "npu:0")
    batch_b = _batch(101, "npu:0")
    global_batch = tuple(torch.cat([a, b], dim=0) for a, b in zip(batch_a, batch_b, strict=True))
    loss, _ = ppo_loss(reference, *global_batch, PPOConfig())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    for expected, actual in zip(reference.parameters(), distributed["params"], strict=True):
        torch.testing.assert_close(expected.detach().cpu(), actual, rtol=1e-4, atol=2e-6)
