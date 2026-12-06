from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from numpy.random import Generator
from scipy.integrate import solve_ivp

from .config import ExperimentConfig, PhysicalConfig


def triplet_pressure_batch(X: np.ndarray, triplets: np.ndarray) -> np.ndarray:
    pressure = np.zeros_like(X, dtype=float)
    for i, j, k in np.asarray(triplets, dtype=int):
        pressure[:, i] += X[:, j] * X[:, k]
        pressure[:, j] += X[:, i] * X[:, k]
        pressure[:, k] += X[:, i] * X[:, j]
    return pressure


def weighted_equilibrium_residual(
    X: np.ndarray,
    R: np.ndarray,
    adjacency: np.ndarray,
    triplets: np.ndarray,
    physical: PhysicalConfig,
) -> np.ndarray:
    bracket = (
        R
        - physical.B_true * X
        - physical.sigma2_true * (X @ adjacency.T)
        - physical.sigma3_true * triplet_pressure_batch(X, triplets)
    )
    return X * bracket


def solve_fixed_point_batch(
    adjacency: np.ndarray,
    triplets: np.ndarray,
    R: np.ndarray,
    X0: np.ndarray,
    config: ExperimentConfig,
    physical: PhysicalConfig,
) -> Tuple[np.ndarray, int, np.ndarray]:
    X = np.maximum(np.asarray(X0, dtype=float), 0.0).copy()
    R = np.asarray(R, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if R.ndim == 1:
        R = R[None, :]

    for iteration in range(1, config.fp_max_iter + 1):
        pressure = physical.sigma2_true * (X @ adjacency.T)
        pressure += physical.sigma3_true * triplet_pressure_batch(X, triplets)
        raw = np.maximum((R - pressure) / physical.B_true, 0.0)
        X_new = (1.0 - config.fp_damping) * X + config.fp_damping * raw
        delta = float(np.max(np.abs(X_new - X)))
        scale = 1.0 + float(np.max(np.abs(X)))
        X = X_new
        if delta <= config.fp_tolerance * scale:
            break
    else:
        raise RuntimeError(
            f"固定点稳态求解未在{config.fp_max_iter}次迭代内收敛；可减小fp_damping。"
        )

    residual = weighted_equilibrium_residual(X, R, adjacency, triplets, physical)
    per_sample = np.max(np.abs(residual), axis=1)
    max_residual = float(np.max(per_sample))
    if max_residual > config.steady_tolerance:
        raise RuntimeError(
            f"固定点解最大稳态残差{max_residual:.3e}超过阈值{config.steady_tolerance:.3e}。"
        )
    return X, iteration, per_sample


def _glv_rhs(
    _time: float,
    x: np.ndarray,
    r: np.ndarray,
    adjacency: np.ndarray,
    triplets: np.ndarray,
    physical: PhysicalConfig,
) -> np.ndarray:
    x = np.maximum(x, 0.0)
    bracket = r - physical.B_true * x - physical.sigma2_true * (adjacency @ x)
    for i, j, k in np.asarray(triplets, dtype=int):
        bracket[i] -= physical.sigma3_true * x[j] * x[k]
        bracket[j] -= physical.sigma3_true * x[i] * x[k]
        bracket[k] -= physical.sigma3_true * x[i] * x[j]
    return x * bracket


def solve_ode_single(
    adjacency: np.ndarray,
    triplets: np.ndarray,
    r: np.ndarray,
    x0: np.ndarray,
    config: ExperimentConfig,
    physical: PhysicalConfig,
) -> Tuple[np.ndarray, int, float]:
    solution = solve_ivp(
        lambda t, y: _glv_rhs(t, y, r, adjacency, triplets, physical),
        (0.0, config.ode_t_end),
        x0,
        method="LSODA",
        rtol=config.ode_rtol,
        atol=config.ode_atol,
    )
    if not solution.success or solution.y.size == 0:
        raise RuntimeError(f"ODE稳态求解失败：{solution.message}")
    x = np.maximum(solution.y[:, -1], 0.0)
    residual = weighted_equilibrium_residual(
        x[None, :], r[None, :], adjacency, triplets, physical
    )
    maximum = float(np.max(np.abs(residual)))
    if maximum > config.steady_tolerance:
        raise RuntimeError(
            f"ODE终点稳态残差{maximum:.3e}超过阈值{config.steady_tolerance:.3e}。"
        )
    return x, int(solution.nfev), maximum


def simulate_states(
    adjacency: np.ndarray,
    triplets: np.ndarray,
    R: np.ndarray,
    X0: np.ndarray,
    config: ExperimentConfig,
    physical: PhysicalConfig,
) -> Tuple[np.ndarray, int, np.ndarray]:
    if config.steady_solver == "fixed_point":
        return solve_fixed_point_batch(adjacency, triplets, R, X0, config, physical)

    outputs = np.empty_like(R, dtype=float)
    total_nfev = 0
    residuals = np.zeros(R.shape[0], dtype=float)
    for row in range(R.shape[0]):
        x, nfev, residual = solve_ode_single(
            adjacency, triplets, R[row], X0[row], config, physical
        )
        outputs[row] = x
        total_nfev += nfev
        residuals[row] = residual
    return outputs, total_nfev, residuals


def generate_unknown_baseline_data(adjacency, triples, config, physical, rng_state, rng_noise):
    shape = (config.m, adjacency.shape[0])
    r0 = rng_state.uniform(1 - config.r0_spread, 1 + config.r0_spread, size=shape[1])
    active = rng_state.random(shape) < config.perturbation_fraction
    local = rng_state.uniform(-config.perturbation_scale, config.perturbation_scale, size=shape)
    common = rng_state.uniform(-0.35 * config.perturbation_scale,
                               0.35 * config.perturbation_scale, size=(shape[0], 1))
    applied = np.maximum(common + active * local, -0.65)
    total_growth = r0[None, :] + applied
    assert total_growth.min() >= 0.20 - 1e-12
    initial = rng_state.uniform(0.15, 0.70, size=shape)
    clean, iterations, residuals = simulate_states(adjacency, triples, total_growth, initial, config, physical)
    observed = np.maximum(clean + config.noise * clean.mean() * rng_noise.standard_normal(shape), 0)
    return {"X": observed, "U": applied, "X_clean": clean, "U_clean": applied,
            "R_total": total_growth, "r0_true": r0, "solver_iterations": iterations,
            "sample_residuals": residuals}


def steady_state_diagnostics(data: Dict[str, np.ndarray | int | float]) -> Dict[str, float | int]:
    X_clean = np.asarray(data["X_clean"], dtype=float)
    residuals = np.asarray(data["sample_residuals"], dtype=float)
    return {
        "sample_count": int(X_clean.shape[0]),
        "node_count": int(X_clean.shape[1]),
        "max_equilibrium_residual": float(np.max(residuals)),
        "median_equilibrium_residual": float(np.median(residuals)),
        "p95_equilibrium_residual": float(np.quantile(residuals, 0.95)),
        "min_state": float(np.min(X_clean)),
        "median_state": float(np.median(X_clean)),
        "max_state": float(np.max(X_clean)),
        "near_zero_fraction_1e8": float(np.mean(X_clean <= 1e-8)),
        "solver_iterations_or_nfev": int(data["solver_iterations"]),
    }
