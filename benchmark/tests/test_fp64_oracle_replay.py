import importlib.util
from pathlib import Path
from types import SimpleNamespace

from q1_ascend.physics.fp64_oracle import FPOracle

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "replay_fp64_oracle", REPO / "benchmark/replay_fp64_oracle.py"
)
assert SPEC is not None and SPEC.loader is not None
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def test_replay_fails_when_only_an_intermediate_step_exceeds_tolerance(monkeypatch, tmp_path):
    original = FPOracle.control_step

    def injected(self, action):
        result = original(self, action)
        step = getattr(self, "_gate_test_step", 0)
        self._gate_test_step = step + 1
        if step == 20:
            result.qpos[0] += 0.01
        return result

    monkeypatch.setattr(FPOracle, "control_step", injected)
    result = replay.run(
        SimpleNamespace(
            golden=REPO / "reports/gpu_precision_replay_2026-12-24",
            official=REPO.parent / "primebot_rl_mjlab",
            output=tmp_path,
            seeds=[42],
            steps=22,
        )
    )
    assert not result["all_steps_pass"]
    assert not result["pass"]
    assert result["checkpoints"]["20"]["qpos"]["pass"]
    assert any(row["first_qpos_over_1e_10"] == 21 for row in result["per_trajectory"].values())
