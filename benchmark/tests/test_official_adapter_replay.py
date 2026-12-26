import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("mujoco_warp")

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "replay_official_adapter", REPO / "benchmark/replay_official_adapter.py"
)
assert SPEC is not None and SPEC.loader is not None
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def test_official_adapter_replay_smoke(tmp_path):
    result = replay.run(
        SimpleNamespace(
            golden=REPO / "reports/gpu_precision_replay_2026-12-24",
            official=REPO.parent / "primebot_rl_mjlab",
            output=tmp_path,
            seeds=[42],
            steps=1,
            atol=1e-5,
            rtol=1e-2,
        )
    )
    assert result["pass"]
    assert all(row["failed_elements"] == 0 for row in result["failures"].values())
