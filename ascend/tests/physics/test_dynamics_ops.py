from pathlib import Path

import numpy as np
import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.dynamics import (
    jacobian_npu,
    mass_matrix_crba_npu,
    mass_matrix_npu,
    rnea_npu,
)
from q1_ascend.physics.operators import batched_fk_npu
from q1_ascend.physics.reference import (
    batched_fk_mujoco,
    jacobian_mujoco,
    mass_matrix_mujoco,
    rnea_mujoco,
)
from q1_ascend.physics.topology import Q1Topology

pytestmark = pytest.mark.npu


@pytest.fixture(scope="module")
def reference():
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0, start_mode="start")
    try:
        yield env, Q1Topology.from_model(env.model, tuple(env.all_body_ids))
    finally:
        env.close()


def _random_state(reference, n=16):
    env, _ = reference
    rng = np.random.default_rng(0)
    qpos = np.repeat(env.default_qpos[None], n, axis=0)
    qpos[:, :3] = rng.normal(size=(n, 3))
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    qpos[:, 3:7] = quat
    qpos[:, 7:] += rng.normal(scale=0.2, size=(n, 22))
    qvel = rng.normal(scale=0.3, size=(n, 28))
    qacc = rng.normal(scale=0.3, size=(n, 28))
    return qpos, qvel, qacc


def test_mass_matrix_matches_mujoco(reference):
    env, topology = reference
    qpos, _, _ = _random_state(reference)
    actual = (
        mass_matrix_npu(torch.from_numpy(qpos).float().to("npu:0"), topology)
        .cpu()
        .numpy()
    )
    expected = mass_matrix_mujoco(env.model, qpos)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(actual, actual.transpose(0, 2, 1), atol=1e-4, rtol=1e-5)


def test_crba_mass_matrix_matches_mujoco(reference):
    env, topology = reference
    qpos, _, _ = _random_state(reference)
    actual = mass_matrix_crba_npu(
        torch.from_numpy(qpos).float().to("npu:0"), topology
    ).cpu().numpy()
    expected = mass_matrix_mujoco(env.model, qpos)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual, actual.transpose(0, 2, 1), atol=0, rtol=0)


def test_jacobian_matches_mujoco(reference):
    env, topology = reference
    qpos, _, _ = _random_state(reference)
    jacp, jacr = jacobian_npu(torch.from_numpy(qpos).float().to("npu:0"), topology)
    actual = (jacp.cpu().numpy(), jacr.cpu().numpy())
    expected = jacobian_mujoco(env.model, tuple(env.all_body_ids), qpos)
    np.testing.assert_allclose(actual[0], expected[0], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual[1], expected[1], atol=2e-6, rtol=2e-6)


def test_rnea_matches_mujoco_normwise(reference):
    env, topology = reference
    qpos, qvel, qacc = _random_state(reference)
    actual = (
        rnea_npu(
            torch.from_numpy(qpos).float().to("npu:0"),
            torch.from_numpy(qvel).float().to("npu:0"),
            torch.from_numpy(qacc).float().to("npu:0"),
            topology,
        )
        .cpu()
        .numpy()
    )
    expected = rnea_mujoco(env.model, qpos, qvel, qacc)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-3
    assert np.max(np.abs(actual - expected)) < 0.1


def test_rnea_excludes_armature_and_mass_includes_it(reference):
    env, topology = reference
    qpos, qvel, _ = _random_state(reference, n=2)
    qvel[:] = 0
    qacc = np.zeros_like(qvel)
    qacc[:, 6:] = 1000.0
    actual = rnea_npu(
        torch.from_numpy(qpos).float().to("npu:0"),
        torch.from_numpy(qvel).float().to("npu:0"),
        torch.from_numpy(qacc).float().to("npu:0"),
        topology,
    ).cpu().numpy()
    expected = rnea_mujoco(env.model, qpos, qvel, qacc)
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-5)
    mass = mass_matrix_npu(torch.from_numpy(qpos).float().to("npu:0"), topology).cpu().numpy()
    np.testing.assert_allclose(
        mass, mass_matrix_mujoco(env.model, qpos), atol=1e-4, rtol=1e-5
    )


def test_rnea_golden_reset_elementwise(reference):
    env, topology = reference
    root = Path(__file__).resolve().parents[3]
    with np.load(root / "reports/gpu_precision_replay_2026-12-24/dynamics/reset_native_mujoco.npz") as data:
        qpos, qvel, qacc = (data[name] for name in ("qpos", "qvel", "qacc"))
    actual = rnea_npu(
        torch.from_numpy(qpos).float().to("npu:0"),
        torch.from_numpy(qvel).float().to("npu:0"),
        torch.from_numpy(qacc).float().to("npu:0"),
        topology,
    ).cpu().numpy()
    expected = rnea_mujoco(env.model, qpos, qvel, qacc)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-2)


def test_rnea_acceleration_is_linear_in_qacc(reference):
    _env, topology = reference
    qpos, qvel, qacc = _random_state(reference, n=4)
    qvel[:] = 0
    tensors = [torch.from_numpy(value).float().to("npu:0") for value in (qpos, qvel)]
    zero = torch.zeros_like(tensors[1])
    bias = rnea_npu(tensors[0], tensors[1], zero, topology).cpu().numpy()
    actual = rnea_npu(
        tensors[0], tensors[1], torch.from_numpy(qacc).float().to("npu:0"), topology
    ).cpu().numpy()
    mass = mass_matrix_npu(tensors[0], topology).cpu().numpy()
    inertial = mass - np.diag(np.asarray(topology.dof_armature, dtype=np.float32))[None]
    expected = bias + (inertial @ qacc[..., None])[..., 0]
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-5)


def test_operators_match_nonreset_golden_trajectories(reference):
    env, topology = reference
    root = Path(__file__).resolve().parents[3]
    states = []
    for seed in (0, 42, 123, 2026):
        for mode in ("zero", "policy"):
            path = root / f"reports/gpu_precision_replay_2026-12-24/dynamics/seed_{seed}/{mode}_native_mujoco_500.npz"
            with np.load(path, allow_pickle=False) as data:
                for frame in (0, 19, 99, 499):
                    states.append(tuple(data[name][frame, 0] for name in ("qpos", "qvel", "qacc")))
    qpos, qvel, qacc = (np.stack([state[index] for state in states]) for index in range(3))
    qp, qv, qa = (torch.from_numpy(value).float().to("npu:0") for value in (qpos, qvel, qacc))
    mass = mass_matrix_npu(qp, topology).cpu().numpy()
    fk = batched_fk_npu(qp, topology).cpu().numpy()
    jacp, jacr = jacobian_npu(qp, topology)
    rnea = rnea_npu(qp, qv, qa, topology).cpu().numpy()
    ref_jacp, ref_jacr = jacobian_mujoco(env.model, tuple(env.all_body_ids), qpos)
    np.testing.assert_allclose(mass, mass_matrix_mujoco(env.model, qpos), atol=1e-5, rtol=1e-2)
    np.testing.assert_allclose(
        fk, batched_fk_mujoco(env.model, tuple(env.all_body_ids), qpos), atol=1e-5, rtol=1e-2
    )
    np.testing.assert_allclose(jacp.cpu().numpy(), ref_jacp, atol=1e-5, rtol=1e-2)
    np.testing.assert_allclose(jacr.cpu().numpy(), ref_jacr, atol=1e-5, rtol=1e-2)
    np.testing.assert_allclose(rnea, rnea_mujoco(env.model, qpos, qvel, qacc), atol=1e-5, rtol=1e-2)


def test_dynamics_rejects_invalid_contract(reference):
    _, topology = reference
    qpos, qvel, qacc = _random_state(reference, n=2)
    qp = torch.from_numpy(qpos).float().to("npu:0")
    qv = torch.from_numpy(qvel).float().to("npu:0")
    qa = torch.from_numpy(qacc).float().to("npu:0")
    with pytest.raises(ValueError, match="批次不能为空"):
        rnea_npu(qp[:0], qv[:0], qa[:0], topology)
    with pytest.raises(ValueError, match="连续"):
        rnea_npu(torch.zeros((2, 58), device="npu:0")[:, ::2], qv, qa, topology)
    with pytest.raises(ValueError, match="连续"):
        rnea_npu(qp, torch.zeros((2, 56), device="npu:0")[:, ::2], qa, topology)
    with pytest.raises(ValueError, match="qacc"):
        rnea_npu(qp, qv, torch.zeros((2, 56), device="npu:0")[:, ::2], topology)
    with pytest.raises(ValueError, match="批次不能为空"):
        mass_matrix_npu(qp[:0], topology)
    with pytest.raises(ValueError, match="连续"):
        jacobian_npu(torch.zeros((2, 58), device="npu:0")[:, ::2], topology)


def test_dynamics_rejects_cpu_and_fp64(reference):
    _, topology = reference
    qpos, qvel, qacc = _random_state(reference, n=2)
    with pytest.raises(ValueError, match="NPU tensor"):
        rnea_npu(
            torch.from_numpy(qpos).float(),
            torch.from_numpy(qvel).float(),
            torch.from_numpy(qacc).float(),
            topology,
        )
    with pytest.raises(ValueError, match="float32"):
        rnea_npu(
            torch.from_numpy(qpos).double().to("npu:0"),
            torch.from_numpy(qvel).double().to("npu:0"),
            torch.from_numpy(qacc).double().to("npu:0"),
            topology,
        )
