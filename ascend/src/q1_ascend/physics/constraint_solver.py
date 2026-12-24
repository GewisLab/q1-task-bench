"""Research-only batched contact constraint solver.

This is an independent physics backend prototype, not a replacement for
MuJoCo's Newton solver. It supports normal-only projected gradient contact
constraints with a fixed iteration count.
"""

from __future__ import annotations

import numpy as np
import torch


def projected_gradient_contact_cpu(
    mass_matrix: np.ndarray,
    jacobian: np.ndarray,
    rhs: np.ndarray,
    bias: np.ndarray,
    contact_mask: np.ndarray,
    iterations: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mass_matrix = np.asarray(mass_matrix, dtype=np.float64)
    jacobian = np.asarray(jacobian, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    contact_mask = np.asarray(contact_mask, dtype=bool)
    if mass_matrix.ndim != 3 or jacobian.ndim != 3 or rhs.ndim != 2 or bias.ndim != 2:
        raise ValueError("invalid solver input rank")
    nenv, nv, _ = mass_matrix.shape
    if jacobian.shape[0] != nenv or jacobian.shape[2] != nv:
        raise ValueError("jacobian shape mismatch")
    if (
        rhs.shape != (nenv, nv)
        or bias.shape != jacobian.shape[:2]
        or contact_mask.shape != bias.shape
    ):
        raise ValueError("solver input shape mismatch")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    minv_jt = np.linalg.solve(mass_matrix, jacobian.transpose(0, 2, 1)).transpose(
        0, 2, 1
    )
    qacc0 = np.linalg.solve(mass_matrix, rhs[..., None]).squeeze(-1)
    diagonal = np.sum(jacobian * minv_jt, axis=-1)
    diagonal = np.where(contact_mask & (diagonal > 1e-12), diagonal, 1.0)
    multiplier = np.zeros_like(bias)
    qacc = qacc0.copy()
    for _ in range(iterations):
        residual = np.einsum("ncd,nd->nc", jacobian, qacc) + bias
        multiplier = np.where(
            contact_mask,
            np.maximum(multiplier + residual / diagonal, 0.0),
            0.0,
        )
        qacc = qacc0 - np.einsum("ncd,nc->nd", minv_jt, multiplier)
    residual = np.einsum("ncd,nd->nc", jacobian, qacc) + bias
    return qacc, multiplier, residual


def _cholesky_solve_npu(factor: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve an SPD system using NPU tensor ops only (no linalg.solve fallback)."""
    nv = factor.shape[-1]
    y = torch.zeros_like(rhs)
    for row in range(nv):
        value = rhs[:, row, :]
        if row:
            value = value - torch.sum(
                factor[:, row, :row].unsqueeze(-1) * y[:, :row, :], dim=1
            )
        y[:, row, :] = value / factor[:, row, row].unsqueeze(-1)
    result = torch.zeros_like(rhs)
    for row in range(nv - 1, -1, -1):
        value = y[:, row, :]
        if row + 1 < nv:
            value = value - torch.sum(
                factor[:, row + 1 :, row].unsqueeze(-1) * result[:, row + 1 :, :], dim=1
            )
        result[:, row, :] = value / factor[:, row, row].unsqueeze(-1)
    return result


def projected_gradient_contact_npu(
    mass_matrix: torch.Tensor,
    jacobian: torch.Tensor,
    rhs: torch.Tensor,
    bias: torch.Tensor,
    contact_mask: torch.Tensor,
    iterations: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normal-only projected gradient contact solve on NPU."""
    if not all(
        isinstance(value, torch.Tensor) and value.is_npu
        for value in (mass_matrix, jacobian, rhs, bias, contact_mask)
    ):
        raise ValueError("all solver inputs must be NPU tensors")
    if any(
        value.dtype != torch.float32 for value in (mass_matrix, jacobian, rhs, bias)
    ):
        raise ValueError("solver inputs must be float32")
    if contact_mask.dtype != torch.bool:
        raise ValueError("contact_mask must be bool")
    if mass_matrix.ndim != 3 or jacobian.ndim != 3 or rhs.ndim != 2 or bias.ndim != 2:
        raise ValueError("invalid solver input rank")
    nenv, nv, _ = mass_matrix.shape
    if jacobian.shape[0] != nenv or jacobian.shape[2] != nv:
        raise ValueError("jacobian shape mismatch")
    if (
        rhs.shape != (nenv, nv)
        or bias.shape != jacobian.shape[:2]
        or contact_mask.shape != bias.shape
    ):
        raise ValueError("solver input shape mismatch")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    factor = torch.linalg.cholesky(mass_matrix)
    minv_jt = _cholesky_solve_npu(factor, jacobian.transpose(1, 2)).transpose(1, 2)
    qacc0 = _cholesky_solve_npu(factor, rhs.unsqueeze(-1)).squeeze(-1)
    diagonal = torch.sum(jacobian * minv_jt, dim=-1)
    diagonal = torch.where(
        contact_mask & (diagonal > 1e-12), diagonal, torch.ones_like(diagonal)
    )
    multiplier = torch.zeros_like(bias)
    qacc = qacc0
    for _ in range(iterations):
        residual = torch.einsum("ncd,nd->nc", jacobian, qacc) + bias
        multiplier = torch.where(
            contact_mask,
            torch.clamp(multiplier + residual / diagonal, min=0.0),
            torch.zeros_like(multiplier),
        )
        qacc = qacc0 - torch.einsum("ncd,nc->nd", minv_jt, multiplier)
    residual = torch.einsum("ncd,nd->nc", jacobian, qacc) + bias
    return qacc, multiplier, residual
