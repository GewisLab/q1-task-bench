import numpy as np
import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.physics.constraint_solver import (
    projected_gradient_contact_cpu,
    projected_gradient_contact_npu,
)

pytestmark = pytest.mark.npu


def test_single_contact_analytic_solution():
    mass = np.eye(3)[None]
    jacobian = np.array([[[1.0, 0.0, 0.0]]])
    rhs = np.array([[1.0, 0.0, 0.0]])
    bias = np.array([[-1.0]])
    mask = np.ones((1, 1), dtype=bool)
    qacc, multiplier, residual = projected_gradient_contact_cpu(
        mass, jacobian, rhs, bias, mask, iterations=8
    )
    np.testing.assert_allclose(qacc, [[1.0, 0.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(multiplier, [[0.0]], atol=1e-12)
    np.testing.assert_allclose(residual, [[0.0]], atol=1e-12)


def test_active_contact_solution():
    mass = np.eye(3)[None]
    jacobian = np.array([[[1.0, 0.0, 0.0]]])
    rhs = np.array([[1.0, 0.0, 0.0]])
    bias = np.array([[1.0]])
    mask = np.ones((1, 1), dtype=bool)
    qacc, multiplier, residual = projected_gradient_contact_cpu(
        mass, jacobian, rhs, bias, mask, iterations=8
    )
    np.testing.assert_allclose(qacc, [[-1.0, 0.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(multiplier, [[2.0]], atol=1e-12)
    np.testing.assert_allclose(residual, [[0.0]], atol=1e-12)


def test_npu_solver_matches_cpu_and_reduces_residual():
    rng = np.random.default_rng(0)
    nenv, nv, nc = 8, 28, 12
    mass = np.eye(nv)[None] + rng.normal(scale=0.01, size=(nenv, nv, nv))
    mass = mass @ mass.transpose(0, 2, 1) + np.eye(nv)[None]
    jacobian = rng.normal(size=(nenv, nc, nv))
    rhs = rng.normal(size=(nenv, nv))
    bias = rng.normal(size=(nenv, nc))
    mask = rng.random((nenv, nc)) > 0.25
    cpu_qacc, cpu_multiplier, _ = projected_gradient_contact_cpu(
        mass, jacobian, rhs, bias, mask, iterations=32
    )
    npu_qacc, npu_multiplier, residual = projected_gradient_contact_npu(
        torch.from_numpy(mass).float().to("npu:0"),
        torch.from_numpy(jacobian).float().to("npu:0"),
        torch.from_numpy(rhs).float().to("npu:0"),
        torch.from_numpy(bias).float().to("npu:0"),
        torch.from_numpy(mask).to("npu:0"),
        iterations=32,
    )
    np.testing.assert_allclose(npu_qacc.cpu().numpy(), cpu_qacc, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(
        npu_multiplier.cpu().numpy(), cpu_multiplier, atol=2e-4, rtol=2e-4
    )
    initial = np.abs(
        np.einsum(
            "ncd,nd->nc", jacobian, np.linalg.solve(mass, rhs[..., None]).squeeze(-1)
        )
        + bias
    )[mask]
    final = np.abs(residual.cpu().numpy())[mask]
    assert final.mean() < initial.mean()
