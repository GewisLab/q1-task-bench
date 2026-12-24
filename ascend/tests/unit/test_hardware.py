import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.hardware import (
    NPUFamily,
    classify_npu,
    compatibility_record,
    require_supported_npu,
)


def test_classify_supported_and_excluded_families():
    assert classify_npu("Ascend910_9382") == NPUFamily.ASCEND_910B
    assert classify_npu("Ascend910C_9501") == NPUFamily.ASCEND_910C
    assert classify_npu("Ascend950_9601") == NPUFamily.ASCEND_950
    assert classify_npu("Ascend310P_Pro") == NPUFamily.ASCEND_310P
    assert classify_npu("Ascend910A") == NPUFamily.OTHER
    assert classify_npu("Ascend910D") == NPUFamily.OTHER


def test_310p_cannot_be_overridden(monkeypatch):
    monkeypatch.setenv("Q1_NPU_FAMILY", "910B")
    assert classify_npu("Ascend310P_Pro") == NPUFamily.ASCEND_310P


@pytest.mark.npu
def test_detect_current_npu_capabilities():
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        pytest.skip("NPU unavailable")
    record = compatibility_record("npu:0")
    capabilities = record["capabilities"]
    assert capabilities["supported"] is True
    assert capabilities["family"] in {"910B", "910C", "950"}
    assert capabilities["cube_core_num"] > 0
    assert capabilities["vector_core_num"] > 0
    assert capabilities["total_memory_mb"] > 0
    assert capabilities["cann_version"] != "unknown"
    assert capabilities["driver_version"] != "unknown"
    require_supported_npu("npu:0")
