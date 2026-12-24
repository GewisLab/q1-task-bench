"""Versioned benchmark report schema shared by CPU, CUDA, and NPU runners."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

REPORT_SCHEMA = "q1-benchmark-report-v2"
METRICS = (
    ("success_rate", "Success Rate", "%", 100.0, True),
    ("mpkpe", "MPKPE", "m", 1.0, False),
    ("r_mpkpe", "R-MPKPE", "m", 1.0, False),
    ("ee_pos_error", "EE Position Error", "m", 1.0, False),
    ("ee_ori_error", "EE Orientation Error", "rad", 1.0, False),
    ("joint_vel_error", "Joint Velocity Error", "rad/s", 1.0, False),
)
THROUGHPUT_METRICS = (
    ("env_steps_per_sec", "Env Steps", "steps/s", 1.0, True),
    ("physics_steps_per_sec", "Physics Steps", "steps/s", 1.0, True),
    ("device_utilization", "Device Utilization", "%", 1.0, True),
)


@dataclass
class BenchmarkReport:
    task_id: str
    mode: str
    backend: str
    policy_device: str
    sim_device: str
    num_episodes: int | None = None
    num_envs: int | None = None
    iterations: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    throughput: dict[str, float] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    wall_time_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema"] = REPORT_SCHEMA
        data["metrics"] = {
            key: round(value, 6)
            for key, value in self.metrics.items()
            if math.isfinite(value)
        }
        data["throughput"] = {
            key: round(value, 3)
            for key, value in self.throughput.items()
            if math.isfinite(value)
        }
        return data
