"""统一精度套件：硬件、Triton、PPO 更新、ONNX 与官方动态对账。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .parity import run_parity as run_official_parity
from .parity_update import run_parity as run_update_parity


def run_suite(
    device: str = "npu:0",
    checkpoint: str | None = None,
    onnx_path: str | None = None,
    motion_file: str | None = None,
    include_official: bool = True,
) -> dict:
    from q1_ascend.hardware import compatibility_record
    from q1_ascend.kernels.native_ops import benchmark_native_ops

    result: dict[str, object] = {
        "hardware": compatibility_record(device),
        "native_ops": benchmark_native_ops(),
        "ppo_update": run_update_parity(device),
    }
    if checkpoint is not None and onnx_path is not None:
        from q1_ascend.tools.onnx_parity import run_parity as run_onnx_parity

        result["onnx"] = run_onnx_parity(checkpoint, onnx_path, device=device)
    if motion_file is not None and include_official:
        result["official_dynamic"] = run_official_parity(motion_file, steps=20)

    native_ops = result["native_ops"]
    native_pass = (
        native_ops["terms"] <= 2e-5
        and native_ops["reward"] <= 1e-6
        and native_ops["obs"] <= 1e-6
    )
    result["native_ops_passed"] = native_pass
    result["core_passed"] = bool(result["ppo_update"]["passed"]) and native_pass
    if "onnx" in result:
        result["core_passed"] = result["core_passed"] and bool(result["onnx"]["passed"])
    result["strict_passed"] = result["core_passed"]
    if "official_dynamic" in result:
        result["strict_passed"] = result["strict_passed"] and bool(result["official_dynamic"]["passed"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--onnx", default=None)
    parser.add_argument("--motion", default=None)
    parser.add_argument("--skip-official", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--strict", action="store_true", help="官方动态物理也必须通过")
    args = parser.parse_args()
    result = run_suite(args.device, args.checkpoint, args.onnx, args.motion, not args.skip_official)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    passed = result["strict_passed"] if args.strict else result["core_passed"]
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
