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


def test_load_official_policy_migrates_vector_log_std(monkeypatch):
    import torch

    ascend = BENCH.parent / "ascend/src"
    monkeypatch.syspath_prepend(str(ascend))
    precision = _load("gpu_precision")
    template = precision.OfficialActorCritic().state_dict()
    actor = {
        "obs_normalizer._mean": torch.zeros(119),
        "obs_normalizer._var": torch.ones(119),
        "distribution.std_param": torch.zeros(22),
    }
    critic = {}
    for name, value in template.items():
        if name.startswith("actor."):
            actor["mlp." + name.removeprefix("actor.")] = value
        elif name.startswith("critic."):
            critic["mlp." + name.removeprefix("critic.")] = value
    monkeypatch.setattr(
        precision.torch, "load",
        lambda *args, **kwargs: {"actor_state_dict": actor, "critic_state_dict": critic},
    )
    policy = precision.load_official_policy("unused.pt", "cpu")
    assert policy.actor_critic.log_std.shape == torch.Size([])


def test_replay_metric_rejects_shape_mismatch(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    replay = _load("replay_npu_precision")
    result = replay._metric("shape", np.zeros(1), np.zeros(2), 1e-5, 1e-2)
    assert not result["pass"]
    assert result["shape_a"] == [1]
    assert result["shape_b"] == [2]
