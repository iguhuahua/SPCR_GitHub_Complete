from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import nnls

from .config import ExperimentConfig


def simple_high_order_meanfield_unknown_baseline(
    X: np.ndarray,
    U: np.ndarray,
    config: ExperimentConfig,
) -> Dict:
    """稳健简单高阶平均场，并对近零状态实施正稳态掩码。

    对节点i仅使用x_i > mf_positive_threshold的稳态样本：
        u_i ~= -r0_i + B x_i + theta2_i mean(x) + theta3_i mean(x)^2.
    """
    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    m, n = X.shape
    mean_x = np.mean(X, axis=1)
    mean_x2 = mean_x * mean_x
    local_design_full = np.column_stack([-np.ones(m), mean_x, mean_x2])
    valid_mask = X > config.mf_positive_threshold
    minimum_required = max(8, int(math.ceil(config.mf_min_valid_fraction * m)))
    valid_counts = np.sum(valid_mask, axis=0)
    if int(np.min(valid_counts)) < minimum_required:
        bad = np.flatnonzero(valid_counts < minimum_required)
        raise RuntimeError(
            "平均场正稳态有效样本不足；节点%s的有效数低于%d。"
            % (bad[:20].tolist(), minimum_required)
        )

    def fit_local(
        B_value: float,
        sample_weights: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        params = np.zeros((n, 3), dtype=float)
        residuals = np.full_like(U, np.nan, dtype=float)
        total_sse = 0.0
        for node in range(n):
            valid = valid_mask[:, node]
            y = U[valid, node] - B_value * X[valid, node]
            design = local_design_full[valid]
            if sample_weights is None:
                weights = np.ones(y.size, dtype=float)
            else:
                weights = np.maximum(sample_weights[valid, node], 1e-8)
            sw = np.sqrt(weights)
            A = design * sw[:, None]
            yw = y * sw
            if config.mf_ridge > 0.0:
                A = np.vstack([A, math.sqrt(config.mf_ridge) * np.eye(3)])
                yw = np.concatenate([yw, np.zeros(3)])
            coef, _ = nnls(A, yw, maxiter=1000)
            params[node] = coef
            residual = y - design @ coef
            residuals[valid, node] = residual
            total_sse += float(np.sum(weights * residual * residual))
        return params, residuals, total_sse

    coarse_grid = np.linspace(0.20, 1.80, 33)
    coarse_scores = []
    for value in coarse_grid:
        _, _, sse = fit_local(float(value))
        coarse_scores.append(sse)
    B_hat = float(coarse_grid[int(np.argmin(coarse_scores))])

    fine_grid = np.linspace(max(0.02, B_hat - 0.08), B_hat + 0.08, 33)
    fine_scores = []
    for value in fine_grid:
        _, _, sse = fit_local(float(value))
        fine_scores.append(sse)
    B_hat = float(fine_grid[int(np.argmin(fine_scores))])

    weights = np.ones_like(U, dtype=float)
    params = np.zeros((n, 3), dtype=float)
    residuals = np.full_like(U, np.nan, dtype=float)
    for _ in range(max(int(config.mf_robust_iterations), 1)):
        params, residuals, _ = fit_local(B_hat, weights)
        r0 = params[:, 0]
        theta2 = params[:, 1]
        theta3 = params[:, 2]
        adjusted = (
            U
            + r0[None, :]
            - mean_x[:, None] * theta2[None, :]
            - mean_x2[:, None] * theta3[None, :]
        )
        valid_weight = weights * valid_mask
        numerator = float(np.sum(valid_weight * X * adjusted))
        denominator = float(np.sum(valid_weight * X * X))
        if denominator > 1e-15:
            B_new = max(numerator / denominator, 0.0)
            B_hat = 0.5 * B_hat + 0.5 * B_new
        params, residuals, _ = fit_local(B_hat, weights)
        finite = np.isfinite(residuals)
        residual_values = residuals[finite]
        center = float(np.median(residual_values))
        mad = float(np.median(np.abs(residual_values - center)))
        scale = max(1.4826 * mad, float(np.std(residual_values)) * 0.10, 1e-12)
        cutoff = max(float(config.mf_huber_delta), 0.5) * scale
        absolute = np.zeros_like(residuals)
        absolute[finite] = np.abs(residuals[finite] - center)
        weights = np.ones_like(U, dtype=float)
        outlier = finite & (absolute > cutoff)
        weights[outlier] = cutoff / np.maximum(absolute[outlier], 1e-15)
        weights[~valid_mask] = 0.0

    r0_hat = params[:, 0]
    theta2 = params[:, 1]
    theta3 = params[:, 2]
    prediction = (
        -r0_hat[None, :]
        + B_hat * X
        + mean_x[:, None] * theta2[None, :]
        + mean_x2[:, None] * theta3[None, :]
    )
    residual = U - prediction
    valid_residual = residual[valid_mask]
    valid_target = U[valid_mask]
    nrmse = float(np.linalg.norm(valid_residual) / max(np.linalg.norm(valid_target), 1e-15))

    positive2 = theta2[theta2 > 1e-12]
    positive3 = theta3[theta3 > 1e-12]
    scale2 = float(np.mean(positive2)) if positive2.size else 1.0
    scale3 = float(np.mean(positive3)) if positive3.size else 1.0

    try:
        condition = float(np.linalg.cond(local_design_full))
    except np.linalg.LinAlgError:
        condition = math.inf

    return {
        "r0_hat": r0_hat,
        "B_hat": float(B_hat),
        "theta2": theta2,
        "theta3": theta3,
        "relative_theta2": np.clip(theta2 / max(scale2, 1e-12), 0.0, 4.0),
        "relative_theta3": np.clip(theta3 / max(scale3, 1e-12), 0.0, 4.0),
        "mean_x": mean_x,
        "mean_x_squared": mean_x2,
        "nrmse": nrmse,
        "condition_number": condition,
        "robust_iterations": int(max(config.mf_robust_iterations, 1)),
        "huber_delta": float(config.mf_huber_delta),
        "positive_threshold": float(config.mf_positive_threshold),
        "minimum_required_valid_samples": int(minimum_required),
        "valid_counts": valid_counts,
        "min_valid_count": int(np.min(valid_counts)),
        "median_valid_count": float(np.median(valid_counts)),
        "max_valid_count": int(np.max(valid_counts)),
        "valid_fraction": float(np.mean(valid_mask)),
        "median_final_weight": float(np.median(weights[valid_mask])),
        "minimum_final_weight": float(np.min(weights[valid_mask])),
        "B_profile_coarse_grid": coarse_grid,
        "B_profile_coarse_sse": np.asarray(coarse_scores),
        "B_profile_fine_grid": fine_grid,
        "B_profile_fine_sse": np.asarray(fine_scores),
    }
