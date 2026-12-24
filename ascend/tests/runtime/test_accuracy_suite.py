from q1_ascend.tools import accuracy_suite


def test_accuracy_suite_fails_on_native_ops_error(monkeypatch):
    monkeypatch.setattr("q1_ascend.hardware.compatibility_record", lambda device: {"capabilities": {}})
    monkeypatch.setattr(
        "q1_ascend.kernels.native_ops.benchmark_native_ops",
        lambda: {"terms": 1e6, "reward": 1e6, "obs": 1e6},
    )
    monkeypatch.setattr(accuracy_suite, "run_update_parity", lambda device: {"passed": True})
    result = accuracy_suite.run_suite(device="cpu", include_official=False)
    assert result["native_ops_passed"] is False
    assert result["core_passed"] is False
    assert result["strict_passed"] is False
