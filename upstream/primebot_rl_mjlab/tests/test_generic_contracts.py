import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from benchmark_schema import BenchmarkReport
from device_plan import resolve_device_plan
from parity_metrics import compare_arrays


def test_device_plan_explicit_npu_keeps_cpu_physics(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "1")
    plan = resolve_device_plan("npu")
    assert plan.policy_device == "npu:0"
    assert plan.sim_device == "cpu"
    assert plan.local_rank == 1


def test_device_plan_cuda_visible(monkeypatch):
    monkeypatch.delenv("PRIMEBOT_DEVICE", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    plan = resolve_device_plan()
    assert plan.policy_device == "cuda:1"
    assert plan.sim_device == "cuda:1"


def test_benchmark_report_filters_nonfinite_values():
    report = BenchmarkReport(
        task_id="Q1-Tracking-No-State-Estimation",
        mode="native",
        backend="native-cpu",
        policy_device="cpu",
        sim_device="cpu",
        metrics={"success_rate": 0.5, "mpkpe": float("nan")},
        throughput={"env_steps_per_s": 123.456},
    )
    data = report.to_dict()
    assert data["schema"] == "q1-benchmark-report-v2"
    assert data["metrics"] == {"success_rate": 0.5}
    assert data["throughput"]["env_steps_per_s"] == 123.456


def test_parity_uses_combined_atol_rtol():
    reference = np.array([1.0, 2.0], dtype=np.float32)
    actual = np.array([1.0005, 2.002], dtype=np.float32)
    result = compare_arrays(reference, actual, atol=1e-3, rtol=1e-3)
    assert result["passed"] is True
    assert result["failed_count"] == 0
    assert result["max_abs"] == pytest.approx(0.002, abs=1e-7)


def test_parity_zero_tolerance_accepts_exact_match():
    values = np.array([0.0, 1.0], dtype=np.float32)
    result = compare_arrays(values, values.copy(), atol=0.0, rtol=0.0)
    assert result["passed"] is True
    assert result["max_scaled_error"] == 0.0
