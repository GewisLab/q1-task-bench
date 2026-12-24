import numpy as np
from q1_ascend.tools.parity import _metric


def test_parity_uses_elementwise_atol_plus_rtol():
    official = np.array([1.0, 100.0])
    native = np.array([1.005, 100.5])
    result = _metric(official, native, atol=1e-5, rel_tol=0.01)
    assert result["max_scaled_error"] <= 1.0
    assert result["failed_count"] == 0

    native = np.array([1.02, 100.0])
    result = _metric(official, native, atol=1e-5, rel_tol=0.01)
    assert result["max_scaled_error"] > 1.0
    assert result["failed_count"] == 1
    assert result["first_failed_index"] == [0]
