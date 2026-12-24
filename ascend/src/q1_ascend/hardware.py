"""跨 Ascend 910B/910C/950 的硬件与软件能力探测。

明确排除 310P。能力层只记录事实与推荐策略，不把某一代 SoC 的实测结论
静默套用到另一代硬件。
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class NPUFamily(str, Enum):
    ASCEND_910B = "910B"
    ASCEND_910C = "910C"
    ASCEND_950 = "950"
    ASCEND_310P = "310P"
    OTHER = "other"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NPUCapabilities:
    family: NPUFamily
    supported: bool
    device_name: str
    device_index: int
    total_memory_mb: int
    cube_core_num: int
    vector_core_num: int
    l2_cache_size: str
    torch_version: str
    torch_npu_version: str
    cann_version: str
    driver_version: str
    triton_version: str | None
    device_count: int
    bf16_supported: bool | None
    fp16_supported: bool | None
    hccl_available: bool
    raw: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["family"] = self.family.value
        return data


def classify_npu(name: str) -> NPUFamily:
    normalized = re.sub(r"[^A-Z0-9]", "", name.upper())
    if "310P" in normalized:
        return NPUFamily.ASCEND_310P
    if "910C" in normalized:
        return NPUFamily.ASCEND_910C
    if "950" in normalized:
        return NPUFamily.ASCEND_950
    if "910B" in normalized or "9382" in normalized:
        return NPUFamily.ASCEND_910B
    override = os.environ.get("Q1_NPU_FAMILY", "").strip().upper()
    if override and ("910" in normalized or "950" in normalized):
        for family in NPUFamily:
            if family.value.upper() == override:
                return family
    if "910A" in normalized or "910D" in normalized:
        return NPUFamily.OTHER
    return NPUFamily.OTHER if normalized else NPUFamily.UNKNOWN


def _cann_version() -> str:
    candidates = [
        Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
        Path("/usr/local/Ascend/ascend-toolkit/version.cfg"),
    ]
    for path in candidates:
        try:
            text = path.read_text(errors="ignore")
            match = re.search(r"Version\s*=\s*([^\s]+)", text, re.IGNORECASE)
            if match:
                return match.group(1)
        except OSError:
            pass
    dirs = sorted(Path("/usr/local/Ascend").glob("cann-*"))
    if dirs:
        return dirs[-1].name.removeprefix("cann-")
    return "unknown"


def _driver_version() -> str:
    try:
        result = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=10, check=False
        )
        match = re.search(r"Version\s*:\s*([^\s]+)", result.stdout)
        return match.group(1) if match else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _triton_version() -> str | None:
    try:
        import triton

        return getattr(triton, "__version__", None)
    except (ImportError, OSError, RuntimeError):
        return None


def _dtype_support(torch, device_index: int, dtype) -> bool | None:
    checker = getattr(torch.npu, f"is_{dtype}_supported", None)
    if checker is None:
        return None
    try:
        return bool(checker(device_index))
    except (RuntimeError, TypeError):
        return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def detect_npu_capabilities(device: str = "npu:0") -> NPUCapabilities:
    import torch
    import torch_npu

    match = re.search(r"(?:npu:)?(\d+)", device)
    device_index = int(match.group(1)) if match else 0
    name = torch.npu.get_device_name(device_index)
    props = torch.npu.get_device_properties(device_index)
    family = classify_npu(name)
    supported = family in {
        NPUFamily.ASCEND_910B,
        NPUFamily.ASCEND_910C,
        NPUFamily.ASCEND_950,
    }
    raw = {key: _json_safe(getattr(props, key)) for key in dir(props) if not key.startswith("_")}
    total_memory = int(getattr(props, "total_memory_mb", 0))
    if total_memory == 0:
        total_memory = int(getattr(props, "total_memory", 0)) // (1024 * 1024)
    l2_cache = getattr(props, "L2_cache_size", "unknown")
    l2_cache_size = f"{int(l2_cache) // (1024 * 1024)}MB" if isinstance(l2_cache, int) else str(l2_cache)
    return NPUCapabilities(
        family=family,
        supported=supported,
        device_name=name,
        device_index=device_index,
        total_memory_mb=total_memory,
        cube_core_num=int(getattr(props, "cube_core_num", 0)),
        vector_core_num=int(getattr(props, "vector_core_num", 0)),
        l2_cache_size=l2_cache_size,
        torch_version=torch.__version__,
        torch_npu_version=getattr(torch_npu, "__version__", "unknown"),
        cann_version=_cann_version(),
        driver_version=_driver_version(),
        triton_version=_triton_version(),
        device_count=torch.npu.device_count(),
        bf16_supported=_dtype_support(torch, device_index, "bf16"),
        fp16_supported=_dtype_support(torch, device_index, "fp16"),
        hccl_available=bool(getattr(torch.distributed, "is_hccl_available", lambda: False)()),
        raw=raw,
    )


def require_supported_npu(device: str = "npu:0") -> NPUCapabilities:
    capabilities = detect_npu_capabilities(device)
    if not capabilities.supported:
        raise RuntimeError(
            f"不支持的 NPU: {capabilities.device_name} ({capabilities.family.value}); "
            "当前仅认证 910B/910C/950，明确排除 310P"
        )
    return capabilities


def compatibility_record(device: str = "npu:0") -> dict[str, Any]:
    capabilities = detect_npu_capabilities(device)
    return {
        "platform": platform.platform(),
        "capabilities": capabilities.to_dict(),
        "certified_families": ["910B", "910C", "950"],
        "excluded_families": ["310P"],
        "note": "能力探测不代表跨代精度认证；未实跑家族必须标记为 uncertified",
    }
