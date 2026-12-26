"""Small, serializable diagnostics for official-vs-adapter physics comparisons."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class StageTrace:
    name: str
    reference: dict[str, np.ndarray] = field(default_factory=dict)
    candidate: dict[str, np.ndarray] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PhysicsDiagnostics:
    metadata: dict[str, Any]
    stages: list[StageTrace] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)

    def add_stage(self, stage: StageTrace) -> None:
        self.stages.append(stage)

    def first_failure(self) -> str | None:
        for stage in self.stages:
            if not all(bool(metric.get("pass", False)) for metric in stage.metrics.values()):
                return stage.name
        return None

    def save(self, directory: str | Path) -> None:
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for stage in self.stages:
            for name, value in stage.reference.items():
                arrays[f"{stage.name}__reference__{name}"] = np.asarray(value)
            for name, value in stage.candidate.items():
                arrays[f"{stage.name}__candidate__{name}"] = np.asarray(value)
        np.savez_compressed(output / "stages.npz", **arrays)
        payload = {
            "metadata": self.metadata,
            "counters": self.counters,
            "first_failure": self.first_failure(),
            "stages": [
                {"name": stage.name, "metrics": stage.metrics}
                for stage in self.stages
            ],
        }
        (output / "summary.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False)
        )
