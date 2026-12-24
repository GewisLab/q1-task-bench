import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.training.ppo import EmpiricalNormalizer, sync_normalizer_distributed

pytestmark = pytest.mark.npu


def _normalizer_worker(rank: int, world_size: int, port: int, output: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    import torch.distributed as dist

    dist.init_process_group(backend="hccl")
    torch.npu.set_device(rank)
    normalizer = EmpiricalNormalizer(4, f"npu:{rank}")
    normalizer._local_count = float(4 + rank * 8)
    normalizer._local_mean = torch.full((4,), rank * 10.0, device=f"npu:{rank}")
    normalizer._local_m2 = torch.full((4,), 2.0 * normalizer._local_count, device=f"npu:{rank}")
    sync_normalizer_distributed(normalizer, f"npu:{rank}", dist)
    # 第二轮使用同样的局部增量，count 应为 32，而不是把全局统计再次 all-reduce。
    normalizer._local_count = float(4 + rank * 8)
    normalizer._local_mean = torch.full((4,), rank * 10.0, device=f"npu:{rank}")
    normalizer._local_m2 = torch.full((4,), 2.0 * normalizer._local_count, device=f"npu:{rank}")
    sync_normalizer_distributed(normalizer, f"npu:{rank}", dist)
    if rank == 0:
        torch.save(
            {
                "mean": normalizer.mean.cpu(),
                "var": normalizer.var.cpu(),
                "count": normalizer.count,
            },
            output,
        )
    dist.destroy_process_group()


def test_distributed_normalizer_uses_chan_variance(tmp_path, monkeypatch):
    if not getattr(torch, "npu", None) or torch.npu.device_count() < 2:
        pytest.skip("requires 2 NPUs")
    monkeypatch.setenv("HCCL_NPU_SOCKET_PORT_RANGE", "26820-26920")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    output = str(tmp_path / "normalizer.pt")
    mp.spawn(_normalizer_worker, args=(2, port, output), nprocs=2, join=True)
    result = torch.load(output, weights_only=False)
    torch.testing.assert_close(result["mean"], torch.full((4,), 7.5))
    torch.testing.assert_close(result["var"], torch.full((4,), 20.75), rtol=1e-5, atol=1e-5)
    assert result["count"] == 32.0
