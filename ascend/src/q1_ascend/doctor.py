"""NPU 容器自检：版本、设备、资产、Torch NPU 与一次反向传播。"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path

from .contracts import ACT_DIM, OBS_DIM
from .devices import collect_environment, resolve_device_plan, summarize_plan
from .hardware import compatibility_record, require_supported_npu


def run_doctor(require_npu: bool = False) -> dict:
    import torch

    plan = resolve_device_plan()
    report: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "device_plan": summarize_plan(plan),
        "environment": collect_environment(),
        "assets": {},
    }
    for key in ("Q1_XML", "Q1_MOTION"):
        value = os.environ.get(key)
        report["assets"][key] = {
            "path": value,
            "exists": bool(value and Path(value).is_file()),
        }
        if require_npu and not (value and Path(value).is_file()):
            raise RuntimeError(f"{key} 未指向有效文件: {value}")

    try:
        result = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=15, check=False
        )
        report["npu_smi"] = result.stdout or result.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        report["npu_smi"] = f"unavailable: {exc}"

    if plan.policy_device.startswith("npu"):
        if not torch.npu.is_available():
            if require_npu:
                raise RuntimeError("请求 NPU，但 torch.npu.is_available() 为 False")
            report["npu_ready"] = False
            return report
        report["hardware"] = compatibility_record(plan.policy_device)
        if require_npu:
            require_supported_npu(plan.policy_device)
        x = torch.randn(16, 16, device=plan.policy_device, requires_grad=True)
        loss = (x @ x).sum()
        loss.backward()
        torch.npu.synchronize()
        report["npu_ready"] = True
        report["npu_matmul_backward"] = float(loss.detach().cpu())
        report["npu_grad_finite"] = bool(torch.isfinite(x.grad).all().cpu())
    else:
        report["npu_ready"] = False
        if require_npu:
            raise RuntimeError(f"当前策略设备不是 NPU: {plan.policy_device}")

    report["contracts"] = {"obs_dim": OBS_DIM, "act_dim": ACT_DIM}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-npu", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = run_doctor(require_npu=args.require_npu)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


if __name__ == "__main__":
    main()
