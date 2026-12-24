"""真实策略推理基准：CPU/NPU batch=1 延迟与批量吞吐。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from q1_ascend.contracts import OBS_DIM
from q1_ascend.runtime.policy import DeterministicPolicy, compile_policy_npu


def _measure(policy: DeterministicPolicy, device: str, batch: int, iters: int, warmup: int = 20) -> dict:
    obs = torch.randn(batch, OBS_DIM, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            policy(obs)
        if device.startswith("npu"):
            torch.npu.synchronize()
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            policy(obs)
            if device.startswith("npu"):
                torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
    samples_np = np.asarray(samples)
    return {
        "batch": batch,
        "p50_ms": float(np.percentile(samples_np, 50)),
        "p99_ms": float(np.percentile(samples_np, 99)),
        "mean_ms": float(samples_np.mean()),
        "samples_per_sec": float(batch * 1000 / samples_np.mean()),
    }


def run_benchmark(checkpoint: str, npu_device: str = "npu:0", iters: int = 200, graph_mode: str = "eager") -> dict:
    torch.set_num_threads(1)
    cpu = DeterministicPolicy.from_checkpoint(checkpoint, device="cpu")
    npu = DeterministicPolicy.from_checkpoint(checkpoint, device=npu_device)
    result = {
        "checkpoint": str(checkpoint),
        "cpu_batch1": _measure(cpu, "cpu", 1, iters),
        "npu_batch1": _measure(npu, npu_device, 1, iters),
        "cpu_batch64": _measure(cpu, "cpu", 64, max(20, iters // 4)),
        "npu_batch64": _measure(npu, npu_device, 64, max(20, iters // 4)),
    }
    if graph_mode == "torchair":
        graph = compile_policy_npu(npu)
        result["npu_graph_batch1"] = _measure(graph, npu_device, 1, iters)
        result["npu_graph_batch64"] = _measure(graph, npu_device, 64, max(20, iters // 4))
        obs = torch.randn(64, 119, device=npu_device)
        with torch.inference_mode():
            eager_output = npu(obs)
            graph_output = graph(obs)
        torch.npu.synchronize()
        result["graph_eager_max_abs"] = float((eager_output - graph_output).abs().max().cpu())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--graph-mode", choices=["eager", "torchair"], default="eager")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = run_benchmark(args.checkpoint, args.device, args.iters, args.graph_mode)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


if __name__ == "__main__":
    main()
