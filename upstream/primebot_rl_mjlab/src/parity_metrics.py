"""Element-wise parity metrics with explicit atol/rtol semantics."""

from __future__ import annotations

import numpy as np


def compare_arrays(
    reference: np.ndarray,
    actual: np.ndarray,
    atol: float,
    rtol: float,
) -> dict:
    reference = np.asarray(reference)
    actual = np.asarray(actual)
    if reference.shape != actual.shape:
        raise ValueError(
            f"shape mismatch: reference {reference.shape}, actual {actual.shape}"
        )
    if atol < 0 or rtol < 0:
        raise ValueError("atol/rtol must be non-negative")
    diff = np.abs(reference - actual)
    denominator = atol + rtol * np.abs(reference)
    scaled = np.divide(
        diff,
        denominator,
        out=np.where(diff == 0, 0.0, np.inf),
        where=denominator != 0,
    )
    failed = np.argwhere(scaled > 1.0)
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0,
        "max_scaled_error": float(scaled.max()) if scaled.size else 0.0,
        "failed_count": int(np.count_nonzero(scaled > 1.0)),
        "first_failed_index": failed[0].tolist() if failed.size else None,
        "passed": bool(np.all(scaled <= 1.0)),
    }
