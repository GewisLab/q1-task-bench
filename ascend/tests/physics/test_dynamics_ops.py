import numpy as np
import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.dynamics import jacobian_npu, mass_matrix_npu, rnea_npu
from q1_ascend.physics.reference import (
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
