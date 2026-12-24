import numpy as np
import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.operators import (
    Q1_NQ,
    Q1_NV,
    Q1Topology,
    batched_fk_cpu,
    batched_fk_mujoco,
    batched_fk_npu,
    explicit_integrate_positions_cpu,
    explicit_integrate_positions_npu,
)


@pytest.fixture(scope="module")
def q1_reference():
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0, start_mode="start")
    try:
        yield env.model, tuple(env.all_body_ids), env.default_qpos.copy()
    finally:
        env.close()


def _random_qpos(default_qpos, n=16):
    rng = np.random.default_rng(0)
    qpos = np.repeat(default_qpos[None], n, axis=0).astype(np.float32)
    qpos[:, :3] = rng.normal(size=(n, 3))
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    qpos[:, 3:7] = quat
    qpos[:, 7:] += rng.normal(scale=0.2, size=(n, 22))
    return qpos


def _npu_available():
    return getattr(torch, "npu", None) is not None and torch.npu.is_available()


def test_q1_topology_contract(q1_reference):
    model, body_ids, _ = q1_reference
    topology = Q1Topology.from_model(model, body_ids)
    assert topology.num_bodies == 26
    assert topology.body_names[0] == "pelvis"
    assert topology.joint_types.count(1) == 1
    assert topology.joint_types.count(2) == 22
    assert topology.joint_types.count(0) == 3
    assert topology.qpos_addresses[0] == 0


def test_batched_fk_cpu_matches_mujoco(q1_reference):
    model, body_ids, default_qpos = q1_reference
    topology = Q1Topology.from_model(model, body_ids)
    qpos = _random_qpos(default_qpos, n=128)
    actual = batched_fk_cpu(qpos, topology)
    expected = batched_fk_mujoco(model, body_ids, qpos)
    assert actual.shape == (128, 26, 7)
    np.testing.assert_allclose(actual[..., :3], expected[..., :3], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(actual[..., 3:], expected[..., 3:], rtol=2e-6, atol=2e-6)


def test_batched_fk_preserves_bone_lengths(q1_reference):
    model, body_ids, default_qpos = q1_reference
    topology = Q1Topology.from_model(model, body_ids)
    poses = batched_fk_cpu(_random_qpos(default_qpos, n=32), topology)
    for child, parent in enumerate(topology.parents):
        if parent < 0:
            continue
        length = np.linalg.norm(poses[:, child, :3] - poses[:, parent, :3], axis=-1)
        expected = float(np.linalg.norm(topology.body_pos[child]))
        np.testing.assert_allclose(length, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.npu
@pytest.mark.skipif(not _npu_available(), reason="NPU unavailable")
def test_batched_fk_npu_matches_mujoco(q1_reference):
    model, body_ids, default_qpos = q1_reference
    topology = Q1Topology.from_model(model, body_ids)
    qpos = _random_qpos(default_qpos, n=128)
    expected = batched_fk_mujoco(model, body_ids, qpos)
    actual = batched_fk_npu(torch.from_numpy(qpos).to("npu:0"), topology).cpu().numpy()
    torch.npu.synchronize()
    np.testing.assert_allclose(actual[..., :3], expected[..., :3], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(actual[..., 3:], expected[..., 3:], rtol=2e-6, atol=2e-6)


def test_explicit_integration_cpu_matches_mujoco(q1_reference):
    model, _, default_qpos = q1_reference
    qpos = _random_qpos(default_qpos).astype(np.float64)
    rng = np.random.default_rng(1)
    qvel = rng.normal(scale=0.3, size=(16, Q1_NV))
    expected = qpos.copy()
    for i in range(len(qpos)):
        expected[i] = qpos[i]
        import mujoco

        mujoco.mj_integratePos(model, expected[i], qvel[i], 0.002)
    actual = explicit_integrate_positions_cpu(qpos, qvel, 0.002)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.npu
@pytest.mark.skipif(not _npu_available(), reason="NPU unavailable")
def test_explicit_integration_npu_matches_mujoco(q1_reference):
    model, _, default_qpos = q1_reference
    qpos = _random_qpos(default_qpos)
    rng = np.random.default_rng(1)
    qvel = rng.normal(scale=0.3, size=(16, Q1_NV)).astype(np.float32)
    expected = qpos.astype(np.float64).copy()
    import mujoco

    for i in range(len(qpos)):
        mujoco.mj_integratePos(model, expected[i], qvel[i].astype(np.float64), 0.002)
    actual = explicit_integrate_positions_npu(
        torch.from_numpy(qpos).to("npu:0"),
        torch.from_numpy(qvel).to("npu:0"),
        0.002,
    ).cpu().numpy()
    torch.npu.synchronize()
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


def test_explicit_integration_quaternion_sign_and_large_velocity(q1_reference):
    model, _, default_qpos = q1_reference
    qpos = _random_qpos(default_qpos, n=4)
    qpos[1, 3:7] *= -1
    qvel = np.zeros((4, Q1_NV), dtype=np.float32)
    qvel[:, 3:6] = np.array([8.0, -5.0, 3.0], dtype=np.float32)
    expected = qpos.astype(np.float64).copy()
    import mujoco

    for i in range(len(qpos)):
        mujoco.mj_integratePos(model, expected[i], qvel[i].astype(np.float64), 0.002)
    actual = explicit_integrate_positions_cpu(qpos, qvel, 0.002)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert actual[0, 3] * actual[1, 3] < 0


def test_explicit_integration_zero_angular_velocity(q1_reference):
    _, _, default_qpos = q1_reference
    qpos = _random_qpos(default_qpos, n=4)
    qvel = np.zeros((4, Q1_NV), dtype=np.float32)
    actual = explicit_integrate_positions_cpu(qpos, qvel, 0.002)
    np.testing.assert_array_equal(actual, qpos)


@pytest.mark.npu
@pytest.mark.skipif(not _npu_available(), reason="NPU unavailable")
def test_explicit_integration_trajectory_matches_cpu(q1_reference):
    _, _, default_qpos = q1_reference
    qpos = _random_qpos(default_qpos, n=8)
    rng = np.random.default_rng(2)
    qvel = rng.normal(scale=0.1, size=(8, Q1_NV)).astype(np.float32)
    cpu = qpos.copy()
    npu = torch.from_numpy(qpos).to("npu:0")
    velocity = torch.from_numpy(qvel).to("npu:0")
    for step in range(100):
        cpu = explicit_integrate_positions_cpu(cpu, qvel, 0.002)
        npu = explicit_integrate_positions_npu(npu, velocity, 0.002)
        if step % 10 == 0:
            torch.npu.synchronize()
            np.testing.assert_allclose(npu.cpu().numpy(), cpu, rtol=3e-6, atol=3e-6)


def test_physics_operators_reject_silent_cpu_fallback(q1_reference):
    model, body_ids, default_qpos = q1_reference
    topology = Q1Topology.from_model(model, body_ids)
    qpos = torch.from_numpy(_random_qpos(default_qpos, n=2))
    with pytest.raises(ValueError, match="NPU tensor"):
        batched_fk_npu(qpos, topology)
    with pytest.raises(ValueError, match="NPU tensor"):
        explicit_integrate_positions_npu(qpos, torch.zeros(2, Q1_NV), 0.002)
    with pytest.raises(TypeError, match="NPU tensor"):
        batched_fk_npu([1, 2, 3], topology)


@pytest.mark.npu
@pytest.mark.skipif(not _npu_available(), reason="NPU unavailable")
def test_physics_operators_reject_noncontiguous_and_mismatched_inputs(q1_reference):
    model, body_ids, default_qpos = q1_reference
    topology = Q1Topology.from_model(model, body_ids)
    qpos = torch.from_numpy(_random_qpos(default_qpos, n=2)).to("npu:0")
    qvel = torch.zeros((2, Q1_NV), dtype=torch.float32, device="npu:0")
    noncontiguous_qpos = qpos.repeat_interleave(2, dim=0)[::2]
    noncontiguous_qvel = qvel.repeat_interleave(2, dim=0)[::2]
    assert not noncontiguous_qpos.is_contiguous()
    assert not noncontiguous_qvel.is_contiguous()
    with pytest.raises(ValueError, match="连续 tensor"):
        batched_fk_npu(noncontiguous_qpos, topology)
    with pytest.raises(ValueError, match="连续 tensor"):
        explicit_integrate_positions_npu(noncontiguous_qpos, qvel, 0.002)
    with pytest.raises(ValueError, match="连续 tensor"):
        explicit_integrate_positions_npu(qpos, noncontiguous_qvel, 0.002)
    with pytest.raises(ValueError, match="连续 tensor"):
        batched_fk_npu(qpos, topology, out=torch.empty(2, 26, 14, device="npu:0")[:, :, ::2])
    with pytest.raises(ValueError, match="连续 tensor"):
        explicit_integrate_positions_npu(
            qpos, qvel, 0.002, out=torch.empty(2, Q1_NQ * 2, device="npu:0")[:, ::2]
        )
    with pytest.raises(ValueError, match="批次不能为空"):
        batched_fk_npu(torch.empty(0, Q1_NQ, device="npu:0"), topology)
    with pytest.raises(ValueError, match="批次不能为空"):
        explicit_integrate_positions_npu(
            torch.empty(0, Q1_NQ, device="npu:0"),
            torch.empty(0, Q1_NV, device="npu:0"),
            0.002,
        )
    if torch.npu.device_count() > 1:
        with pytest.raises(ValueError, match="同一 NPU 设备"):
            explicit_integrate_positions_npu(qpos, qvel.to("npu:1"), 0.002)
        with pytest.raises(ValueError, match="同一 NPU 设备"):
            batched_fk_npu(
                qpos,
                topology,
                out=torch.empty(2, 26, 7, device="npu:1"),
            )
