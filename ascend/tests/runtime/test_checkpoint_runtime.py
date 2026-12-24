from pathlib import Path

import pytest
import torch
from q1_ascend.contracts import ACT_DIM, OBS_DIM
from q1_ascend.runtime.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from q1_ascend.runtime.policy import DeterministicPolicy, export_policy_onnx
from q1_ascend.tools.onnx_parity import run_parity
from q1_ascend.training.ppo import ActorCritic, EmpiricalNormalizer, PPOConfig, ppo_loss


def test_checkpoint_policy_roundtrip(tmp_path: Path):
    torch.manual_seed(0)
    net = ActorCritic(OBS_DIM, ACT_DIM)
    normalizer = EmpiricalNormalizer(OBS_DIM, "cpu", eps=1e-6)
    obs = torch.randn(8, OBS_DIM)
    normalizer(obs)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    path = tmp_path / "model.pt"
    save_checkpoint(path, net, normalizer, 7, {"seed": 0}, optimizer=optimizer)

    loaded = load_checkpoint(path)
    assert loaded.iteration == 7
    assert loaded.schema == "q1-ascend-checkpoint-v2"
    assert loaded.optimizer_state is not None
    policy = DeterministicPolicy.from_checkpoint(path, device="cpu")
    sample = torch.randn(4, OBS_DIM)
    actual = policy(sample)
    normalized = normalizer.normalize_only(sample)
    expected = net(normalized)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_legacy_vector_log_std_migrates_to_scalar(tmp_path: Path):
    net = ActorCritic(OBS_DIM, ACT_DIM)
    state = net.state_dict()
    state["log_std"] = torch.linspace(-0.2, 0.2, ACT_DIM)
    migrated = ActorCritic(OBS_DIM, ACT_DIM)
    migrated.load_state_dict(state)
    torch.testing.assert_close(migrated.log_std, state["log_std"].mean())


def test_periodic_checkpoint_preserves_best_reward(tmp_path: Path):
    net = ActorCritic(OBS_DIM, ACT_DIM)
    normalizer = EmpiricalNormalizer(OBS_DIM, "cpu")
    path = tmp_path / "model_10.pt"
    save_checkpoint(path, net, normalizer, 10, {}, best_ep_ret=123.5)
    assert load_checkpoint(path).raw["best_ep_ret"] == 123.5


def test_resume_matches_uninterrupted_cpu_training(tmp_path: Path):
    torch.manual_seed(3)
    initial = ActorCritic(OBS_DIM, ACT_DIM)
    normalizer = EmpiricalNormalizer(OBS_DIM, "cpu")
    optimizer = torch.optim.Adam(initial.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(9)
    batches = [
        (
            torch.randn(64, OBS_DIM, generator=generator),
            torch.randn(64, ACT_DIM, generator=generator) * 0.1,
            torch.randn(64, generator=generator) * 0.1,
            torch.randn(64, generator=generator),
            torch.randn(64, generator=generator),
            torch.randn(64, generator=generator),
        )
        for _ in range(2)
    ]

    def step(net, opt, norm, batch):
        norm(batch[0])
        loss, _ = ppo_loss(net, *batch, PPOConfig())
        opt.zero_grad()
        loss.backward()
        opt.step()

    step(initial, optimizer, normalizer, batches[0])
    checkpoint = tmp_path / "resume.pt"
    save_checkpoint(checkpoint, initial, normalizer, 1, {}, optimizer=optimizer)
    step(initial, optimizer, normalizer, batches[1])

    loaded = load_checkpoint(checkpoint)
    resumed = ActorCritic(OBS_DIM, ACT_DIM)
    resumed.load_state_dict(loaded.model_state)
    resumed_normalizer = EmpiricalNormalizer(OBS_DIM, "cpu", eps=loaded.normalizer["eps"])
    resumed_normalizer.mean = loaded.normalizer["mean"].clone()
    resumed_normalizer.var = loaded.normalizer["var"].clone()
    resumed_normalizer.count = loaded.normalizer["count"]
    resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=1e-3)
    resumed_optimizer.load_state_dict(loaded.optimizer_state)
    restore_rng(loaded.raw.get("rng"))
    step(resumed, resumed_optimizer, resumed_normalizer, batches[1])

    for expected, actual in zip(initial.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(normalizer.mean, resumed_normalizer.mean, rtol=0, atol=0)
    torch.testing.assert_close(normalizer.var, resumed_normalizer.var, rtol=0, atol=0)


def test_onnx_export_matches_pytorch(tmp_path: Path):
    ort = pytest.importorskip("onnxruntime")
    del ort
    torch.manual_seed(1)
    net = ActorCritic(OBS_DIM, ACT_DIM)
    normalizer = EmpiricalNormalizer(OBS_DIM, "cpu")
    normalizer(torch.randn(8, OBS_DIM))
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, net, normalizer, 1, {})
    onnx_path = tmp_path / "policy.onnx"
    export_policy_onnx(DeterministicPolicy.from_checkpoint(checkpoint), onnx_path)
    result = run_parity(str(checkpoint), str(onnx_path), device="cpu", samples=8, atol=1e-5)
    assert result["passed"], result

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    policy = DeterministicPolicy.from_checkpoint(checkpoint, device="cpu")
    for batch in (1, 2, 63, 64, 129):
        obs = torch.randn(batch, OBS_DIM)
        with torch.inference_mode():
            expected = policy(obs).numpy()
        actual = session.run(None, {"obs": obs.numpy()})[0]
        torch.testing.assert_close(torch.from_numpy(actual), torch.from_numpy(expected), rtol=1e-4, atol=1e-5)
