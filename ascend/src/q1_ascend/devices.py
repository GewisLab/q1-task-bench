"""设备抽象层：让同一份训练/评测代码在 GPU 与 NPU 上运行。

设计（见 docs/ADAPTATION_PLAN.md §1）：
  - ``policy_device``：策略网络所在设备（cuda:N / npu:N / cpu）。
  - ``sim_device``：物理仿真所在设备。Warp 只有 CUDA 后端，因此 NPU 模式下
    仿真固定走 CPU（原生 MuJoCo 多进程或 warp CPU 后端），由 rsl_rl 在两端搬运数据。

优先级（与上游 PR #1 的 resolve_training_device 一致，便于对齐）：
  1. ``PRIMEBOT_DEVICE`` 环境变量（显式覆盖，如 "npu:0" / "cuda:0" / "cpu"）
  2. ``CUDA_VISIBLE_DEVICES`` 非空 → cuda:{LOCAL_RANK}（原有行为）
  3. ``ASCEND_RT_VISIBLE_DEVICES`` 非空 → npu:{LOCAL_RANK}
  4. 否则 cpu

本模块同时被两条路径复用：
  - 官方栈补丁（primebot_rl_mjlab/scripts/train.py 的设备解析）
  - 本仓库的原生 MuJoCo 后端（src/q1_ascend/training/ppo.py）
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DevicePlan:
    """一次设备解析的结果。"""

    policy_device: str      # cuda:0 / npu:0 / cpu
    sim_device: str         # 与 policy_device 相同，或 cpu（NPU 模式）
    rank: int               # 分布式 rank（RANK 环境变量）
    local_rank: int         # 本进程在节点内的序号（LOCAL_RANK）
    source: str             # 解析来源，便于日志归因


def resolve_device_plan(explicit: str | None = None) -> DevicePlan:
    """按优先级解析 (policy_device, sim_device)。

    Args:
        explicit: 显式设备字符串；为 None 时读 ``PRIMEBOT_DEVICE`` 环境变量。
    """
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    requested = explicit if explicit is not None else os.environ.get("PRIMEBOT_DEVICE", "")
    if requested:
        policy = _normalize_device(requested)
        return DevicePlan(
            policy_device=policy,
            sim_device="cpu" if policy.startswith("npu") else policy,
            rank=rank,
            local_rank=local_rank,
            source="PRIMEBOT_DEVICE/explicit",
        )

    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible != "":
        return DevicePlan(
            policy_device=f"cuda:{local_rank}",
            sim_device=f"cuda:{local_rank}",
            rank=rank,
            local_rank=local_rank,
            source="CUDA_VISIBLE_DEVICES",
        )

    npu_visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if npu_visible != "":
        return DevicePlan(
            policy_device=f"npu:{local_rank}",
            sim_device="cpu",
            rank=rank,
            local_rank=local_rank,
            source="ASCEND_RT_VISIBLE_DEVICES",
        )

    return DevicePlan(
        policy_device="cpu",
        sim_device="cpu",
        rank=rank,
        local_rank=local_rank,
        source="default",
    )


def _normalize_device(device: str) -> str:
    """规范化设备字符串，缺失索引时补 0。"""
    device = device.strip().lower()
    if device in ("cuda", "npu"):
        return f"{device}:0"
    return device


def torch_device(plan: DevicePlan) -> Any:
    """把 DevicePlan 转成 torch.device（延迟 import torch）。"""
    import torch

    return torch.device(plan.policy_device)


# ---- 可用性探测（不依赖 torch 已 import） ----

def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def npu_available() -> bool:
    try:
        import torch
        import torch_npu  # noqa: F401

        return bool(torch.npu.is_available())
    except (ImportError, RuntimeError):
        return False


def warp_cuda_available() -> bool:
    """mujoco_warp 的 CUDA 后端是否可用（官方栈 GPU 快速仿真的前提）。"""
    try:
        import mujoco_warp  # noqa: F401

        return cuda_available()
    except ImportError:
        return False


def summarize_plan(plan: DevicePlan) -> str:
    """生成人类可读的设备摘要（用于启动日志）。"""
    parts = [f"device={plan.policy_device}", f"sim_device={plan.sim_device}"]
    if plan.source != "default":
        parts.append(f"via {plan.source}")
    if plan.policy_device.startswith("cuda"):
        try:
            import torch

            name = torch.cuda.get_device_name(plan.local_rank)
            parts.append(f"({name})")
        except (ImportError, RuntimeError):
            pass
    if plan.policy_device.startswith("npu"):
        try:
            import torch
            import torch_npu  # noqa: F401

            name = torch.npu.get_device_name(plan.local_rank)
            parts.append(f"({name})")
        except (ImportError, RuntimeError):
            pass
    return " ".join(parts)


# ---- 后端选择 ----

def select_backend(preferred: str = "auto") -> str:
    """选择物理后端。

    Returns:
        ``"warp-cuda"``   —— mujoco_warp CUDA 后端（GPU 快速仿真，官方栈默认）
        ``"native-cpu"``  —— 原生 MuJoCo 多进程（NPU 模式或无 warp CUDA 时）
    """
    if preferred != "auto":
        return preferred
    return "warp-cuda" if warp_cuda_available() else "native-cpu"


def collect_environment() -> dict[str, Any]:
    """采集环境信息，供 benchmark 报告归因。"""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cuda_available": cuda_available(),
        "npu_available": npu_available(),
        "warp_cuda_available": warp_cuda_available(),
        "torch": None,
        "torch_npu": None,
        "mujoco": None,
        "warp": None,
        "gpu_name": None,
        "npu_name": None,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import torch_npu

        info["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
        if info["npu_available"]:
            import torch

            info["npu_name"] = torch.npu.get_device_name(0)
    except ImportError:
        pass
    for mod, key in (("mujoco", "mujoco"), ("warp", "warp")):
        try:
            info[key] = __import__(mod).__version__
        except (ImportError, AttributeError):
            pass
    return info
