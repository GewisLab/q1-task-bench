"""Vendor-neutral policy/simulation device resolution for Q1 runners."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DevicePlan:
    policy_device: str
    sim_device: str
    rank: int
    local_rank: int
    source: str


def resolve_device_plan(explicit: str | None = None) -> DevicePlan:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    requested = (
        explicit if explicit is not None else os.environ.get("PRIMEBOT_DEVICE", "")
    )
    if requested:
        policy = _normalize_device(requested)
        return DevicePlan(
            policy_device=policy,
            sim_device="cpu" if policy.startswith("npu") else policy,
            rank=rank,
            local_rank=local_rank,
            source="explicit",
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
    return DevicePlan("cpu", "cpu", rank, local_rank, "default")


def _normalize_device(device: str) -> str:
    device = device.strip().lower()
    return f"{device}:0" if device in {"cuda", "npu"} else device
