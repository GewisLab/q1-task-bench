import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mjlab")
pytest.importorskip("mujoco_warp")

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "replay_npu_policy_official", REPO / "benchmark/replay_npu_policy_official.py"
)
assert SPEC is not None and SPEC.loader is not None
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def test_npu_policy_official_replay_smoke(tmp_path):
    result = replay.run(
        SimpleNamespace(
            golden=REPO / "reports/gpu_precision_replay_2026-12-24",
            official=REPO.parent / "primebot_rl_mjlab",
            checkpoint=REPO.parent / "primebot_rl_mjlab/logs/rsl_rl/q1_tracking/2026-10-10_17-46-17/model_30000.pt",
            output=tmp_path,
            device="npu:0",
            seed=42,
            steps=1,
            atol=1e-5,
            rtol=1e-2,
        )
    )
    assert result["pass"]
    assert result["action_npu_vs_cpu"]["pass"]
    assert all(row["pass"] for row in result["fields"].values())
