import importlib.util
import json
from pathlib import Path

import numpy as np
from q1_ascend.physics.diagnostics import PhysicsDiagnostics, StageTrace

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "compare_official_physics", REPO / "benchmark/compare_official_physics.py"
)
assert SPEC is not None and SPEC.loader is not None
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def test_diagnostics_save_and_first_failure(tmp_path):
    diagnostics = PhysicsDiagnostics(metadata={"backend": "test"})
    diagnostics.add_stage(
        StageTrace(
            name="fk",
            reference={"value": np.zeros(1)},
            candidate={"value": np.ones(1)},
            metrics={"value": {"pass": False}},
        )
    )
    diagnostics.save(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["first_failure"] == "fk"
    assert (tmp_path / "stages.npz").exists()


def test_compare_metric_rejects_shape_mismatch():
    metric = compare._metric("x", np.zeros(1), np.zeros(2), 1e-5, 1e-3)
    assert not metric["pass"]
    assert metric["shape_a"] == [1]
    assert metric["shape_b"] == [2]
