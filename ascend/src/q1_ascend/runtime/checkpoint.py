"""Checkpoint 读写与官方/native 格式适配。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..contracts import CHECKPOINT_SCHEMA, OBS_DIM


@dataclass
class LoadedCheckpoint:
    model_state: Mapping[str, torch.Tensor]
    normalizer: Mapping[str, torch.Tensor] | None
    iteration: int
    config: dict[str, Any]
    optimizer_state: Mapping[str, Any] | None
    schema: str
    raw: Mapping[str, Any]


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    normalizer: Any,
    iteration: int,
    config: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    best_ep_ret: float | None = None,
) -> None:
    """保存带 schema 的 native checkpoint，并保留续训所需状态。"""
    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "model": model.state_dict(),
        "iter": int(iteration),
        "cfg": dict(config),
        "normalizer": {
            "mean": normalizer.mean.detach().cpu(),
            "var": normalizer.var.detach().cpu(),
            "count": float(normalizer.count),
            "eps": float(normalizer.eps),
        },
        "rng": {
            "python": __import__("random").getstate(),
            "numpy": __import__("numpy").random.get_state(),
            "torch": torch.random.get_rng_state(),
        },
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    try:
        parameter = next(model.parameters())
        if parameter.device.type == "npu":
            payload["rng"]["npu"] = torch.npu.get_rng_state(parameter.device).cpu()
    except (StopIteration, RuntimeError, AttributeError):
        pass
    if best_ep_ret is not None and math.isfinite(best_ep_ret):
        payload["best_ep_ret"] = float(best_ep_ret)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> LoadedCheckpoint:
    """加载 native checkpoint；兼容历史 ``model``/``policy`` 两种键名。"""
    raw = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(raw, Mapping):
        raise TypeError(f"checkpoint 顶层不是 mapping: {path}")
    model_state = raw.get("model", raw.get("policy"))
    if model_state is None:
        raise ValueError(f"checkpoint 缺少 model/policy 权重: {path}")
    normalizer = raw.get("normalizer")
    if normalizer is not None:
        mean = normalizer["mean"]
        var = normalizer["var"]
        if tuple(mean.shape) != (OBS_DIM,) or tuple(var.shape) != (OBS_DIM,):
            raise ValueError(
                f"normalizer 形状错误: mean={tuple(mean.shape)}, var={tuple(var.shape)}"
            )
    return LoadedCheckpoint(
        model_state=model_state,
        normalizer=normalizer,
        iteration=int(raw.get("iter", 0)),
        config=dict(raw.get("cfg", {})),
        optimizer_state=raw.get("optimizer"),
        schema=str(raw.get("schema", "q1-ascend-checkpoint-v1")),
        raw=raw,
    )


def restore_rng(state: Mapping[str, Any] | None, device: str = "cpu") -> None:
    if not state:
        return
    import random

    import numpy as np

    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.random.set_rng_state(state["torch"].cpu())
    if "npu" in state and str(device).startswith("npu"):
        torch.npu.set_rng_state(state["npu"].cpu(), torch.device(device))
