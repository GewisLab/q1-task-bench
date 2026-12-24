"""对账 PyTorch CPU、Torch NPU 与 ONNX Runtime 的策略输出。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from q1_ascend.contracts import OBS_DIM
from q1_ascend.runtime.policy import DeterministicPolicy


def run_parity(
    checkpoint: str,
    onnx_path: str,
    device: str = "npu:0",
    samples: int = 64,
    atol: float = 1e-3,
    rtol: float = 0.01,
) -> dict:
    import onnxruntime as ort

    generator = torch.Generator(device="cpu").manual_seed(0)
    obs = torch.randn(samples, OBS_DIM, generator=generator)
    with torch.inference_mode():
        cpu_output = DeterministicPolicy.from_checkpoint(checkpoint, device="cpu")(obs).numpy()
        npu_output = (
            DeterministicPolicy.from_checkpoint(checkpoint, device=device)(obs.to(device)).cpu().numpy()
            if device.startswith("npu")
            else None
        )
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_output = session.run(None, {"obs": obs.numpy()})[0]
    cpu_onnx_pass = bool(np.allclose(cpu_output, onnx_output, atol=atol, rtol=rtol))
    cpu_npu_pass = (
        bool(np.allclose(cpu_output, npu_output, atol=atol, rtol=rtol))
        if npu_output is not None else None
    )
    npu_onnx_pass = (
        bool(np.allclose(npu_output, onnx_output, atol=atol, rtol=rtol))
        if npu_output is not None else None
    )
    result = {
        "checkpoint": str(checkpoint),
        "onnx": str(onnx_path),
        "samples": samples,
        "cpu_npu_max_abs": float(np.max(np.abs(cpu_output - npu_output))) if npu_output is not None else None,
        "cpu_onnx_max_abs": float(np.max(np.abs(cpu_output - onnx_output))),
        "npu_onnx_max_abs": float(np.max(np.abs(npu_output - onnx_output))) if npu_output is not None else None,
        "atol": atol,
        "rtol": rtol,
        "cpu_onnx_pass": cpu_onnx_pass,
        "cpu_npu_pass": cpu_npu_pass,
        "npu_onnx_pass": npu_onnx_pass,
    }
    result["passed"] = cpu_onnx_pass and cpu_npu_pass is not False and npu_onnx_pass is not False
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = run_parity(args.checkpoint, args.onnx, args.device, args.samples, args.atol, args.rtol)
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
