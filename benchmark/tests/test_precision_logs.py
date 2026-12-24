"""CPU tests for replayable precision-log tooling."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_compare_accepts_matching_arrays(tmp_path):
    compare = _load("compare_precision_npz")
    ref = tmp_path / "zero_warp_cuda_20.npz"
    np.savez(ref, qpos=np.zeros((2, 1, 29), np.float32), nefc=np.ones((2, 1), np.int32))
    result = compare.compare_file(ref, ref, 1e-5, 1e-2)
    assert result["pass"]


def test_compare_rejects_discrete_mismatch(tmp_path):
    compare = _load("compare_precision_npz")
    ref = tmp_path / "ref.npz"
    candidate = tmp_path / "candidate.npz"
    np.savez(ref, nefc=np.ones((2, 1), np.int32))
    np.savez(candidate, nefc=np.zeros((2, 1), np.int32))
    result = compare.compare_file(ref, candidate, 1e-5, 1e-2)
    assert not result["pass"]
    assert result["failed"] == ["nefc"]


def test_compare_handles_empty_float_arrays(tmp_path):
    compare = _load("compare_precision_npz")
    ref = tmp_path / "ref.npz"
    np.savez(ref, empty=np.empty((0, 119), np.float32))
    assert compare.compare_file(ref, ref, 1e-5, 1e-2)["pass"]
