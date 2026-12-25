"""Shared joint-limit impedance and nonnegative QP helpers."""

from __future__ import annotations

import numpy as np


def impedance(position: float, solimp: np.ndarray) -> float:
    d0, d1, width, midpoint, power = (float(value) for value in solimp)
    width = max(width, 1e-15)
    power = max(power, 1.0)
    if d0 == d1:
        return 0.5 * (d0 + d1)
    if abs(position) >= width:
        return d1
    x = abs(position) / width
    if power == 1.0:
        y = x
    elif power == 2.0:
        a = 2.0 if midpoint == 0.5 else 1.0 / midpoint
        b = 2.0 if midpoint == 0.5 else 1.0 / (1.0 - midpoint)
        y = a * x * x if x <= midpoint else 1.0 - b * (1.0 - x) ** 2
    else:
        a = midpoint ** (1.0 - power)
        b = (1.0 - midpoint) ** (1.0 - power)
        y = a * x**power if x <= midpoint else 1.0 - b * (1.0 - x) ** power
    return d0 + y * (d1 - d0)


def solve_limit_qp(matrix: np.ndarray, linear: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve min .5 f'Df + b'f subject to f >= 0 with a feasible active set."""
    count = linear.size
    force = np.zeros(count, dtype=np.float64)
    if count == 0:
        return force, 0.0
    working = set(range(count))
    tolerance = 1e-12
    for _ in range(20 * count + 200):
        gradient = matrix @ force + linear
        free = [index for index in range(count) if index not in working]
        bound = sorted(working)
        current_kkt = max(
            float(np.max(np.abs(gradient[free]))) if free else 0.0,
            max(0.0, -min(gradient[index] for index in bound)) if bound else 0.0,
            max(0.0, -float(np.min(force))),
        )
        if current_kkt <= 1e-10:
            break
        direction = np.zeros(count, dtype=np.float64)
        if free:
            direction[free] = np.linalg.solve(
                matrix[np.ix_(free, free)], -gradient[free]
            )
        if np.max(np.abs(direction)) <= tolerance:
            if not working:
                break
            indices = sorted(working)
            multipliers = gradient[indices]
            leaving_position = int(np.argmin(multipliers))
            if multipliers[leaving_position] >= -tolerance:
                break
            working.remove(indices[leaving_position])
            continue
        alpha = 1.0
        blocking = None
        for index in range(count):
            if index in working or direction[index] >= 0:
                continue
            candidate = -force[index] / direction[index]
            if candidate < alpha:
                alpha = max(0.0, candidate)
                blocking = index
        force = force + alpha * direction
        force[np.abs(force) <= tolerance] = 0.0
        if blocking is not None:
            working.add(blocking)
    else:
        raise RuntimeError("关节限位 QP 主动集未收敛")

    gradient = matrix @ force + linear
    free = [index for index in range(count) if index not in working]
    free_residual = float(np.max(np.abs(gradient[free]))) if free else 0.0
    bound = sorted(working)
    bound_residual = max(0.0, -min(gradient[index] for index in bound)) if bound else 0.0
    force_residual = max(0.0, -float(np.min(force)))
    kkt = max(free_residual, bound_residual, force_residual)
    if kkt > 1e-8:
        raise RuntimeError(f"关节限位 QP KKT 残差过大: {kkt}")
    return force, kkt
