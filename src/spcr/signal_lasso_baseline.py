from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import sparse


def _sparse_storage_megabytes(matrix) -> float:
    if sparse.issparse(matrix):
        return float(
            (
                matrix.data.nbytes
                + matrix.indices.nbytes
                + matrix.indptr.nbytes
            )
            / 1e6
        )
    return float(np.asarray(matrix).nbytes / 1e6)


def _power_lipschitz(matrix, columns: int, rows: int) -> float:
    """Estimate ||matrix||_2^2 / rows without forming a dense Gram matrix."""
    vector = np.ones(int(columns), dtype=float)
    vector /= max(float(np.linalg.norm(vector)), 1e-12)
    eigenvalue = 1.0
    for _ in range(10):
        projected = matrix.dot(vector)
        updated = matrix.T.dot(projected)
        norm = float(np.linalg.norm(updated))
        if norm <= 1e-15:
            return 1.0
        vector = updated / norm
        eigenvalue = float(vector @ matrix.T.dot(matrix.dot(vector)))
    return max(eigenvalue / max(int(rows), 1), 1e-10)


def _signal_lasso_proximal(
    point: np.ndarray,
    step: float,
    alpha_q: np.ndarray,
    beta_q: np.ndarray,
    target_q: np.ndarray,
) -> np.ndarray:
    """Prox for q >= 0 with L1 and shifted-L1 penalties."""
    left = np.clip(
        point - step * (alpha_q - beta_q),
        0.0,
        target_q,
    )
    right = np.maximum(
        target_q,
        point - step * (alpha_q + beta_q),
    )
    zero = np.zeros_like(point)
    target = target_q
    candidates = np.vstack((zero, target, left, right))
    values = (
        0.5 * (candidates - point[None, :]) ** 2
        + step * (
            alpha_q[None, :] * candidates
            + beta_q[None, :] * np.abs(candidates - target[None, :])
        )
    )
    choices = np.argmin(values, axis=0)
    return candidates[choices, np.arange(point.size)]


def _fit_signal_lasso_sparse(
    design,
    target: np.ndarray,
    protected: int,
    signal_targets: np.ndarray,
    alpha_ratio: float,
    beta_ratio: float,
    max_iter: int,
    tol: float,
) -> Tuple[np.ndarray, Dict]:
    """Gram-coordinate implementation of the same nonnegative objective."""
    A = design.tocsr() if sparse.issparse(design) else np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float).ravel()
    m, p = A.shape
    protected = int(np.clip(protected, 0, p))
    scales = np.sqrt(
        np.asarray(A.power(2).mean(axis=0)).ravel()
        if sparse.issparse(A)
        else np.mean(A * A, axis=0)
    )
    scales = np.maximum(scales, 1e-12)
    normalized = (
        A @ sparse.diags(1.0 / scales)
        if sparse.issparse(A)
        else A / scales[None, :]
    )

    physical_targets = np.maximum(
        np.asarray(signal_targets, dtype=float).ravel(),
        0.0,
    )
    physical_targets[:protected] = 0.0
    target_q = physical_targets * scales
    positive_targets = target_q[protected:][target_q[protected:] > 1e-12]
    if positive_targets.size:
        alpha_signal = float(np.median(positive_targets))
    else:
        alpha_signal = float(
            np.max(np.abs(normalized.T.dot(y))) / max(m, 1)
        )
    alpha_signal = max(alpha_signal, 1e-12)
    alpha = max(float(alpha_ratio), 0.0) * alpha_signal
    beta = max(float(beta_ratio), 0.0) * alpha_signal
    alpha_q = np.zeros(p, dtype=float)
    beta_q = np.zeros(p, dtype=float)
    alpha_q[protected:] = alpha / scales[protected:]
    beta_q[protected:] = beta / scales[protected:]

    # Coordinate descent only needs the Gram matrix of the normalized
    # dictionary.  Its dimension is the number of candidate terms, which is
    # small compared with the number of steady-state observation rows.
    gram = (normalized.T @ normalized).toarray() / max(m, 1)
    gram = 0.5 * (gram + gram.T)
    rhs = np.asarray(normalized.T.dot(y)).ravel() / max(m, 1)
    diagonal = np.maximum(np.diag(gram), 1e-12)
    q = np.zeros(p, dtype=float)
    gradient = -rhs.copy()
    converged = False
    iterations = 0
    for iteration in range(max(int(max_iter), 1)):
        max_change = 0.0
        for index in range(p):
            norm = float(diagonal[index])
            old = float(q[index])
            # ``gradient`` stores G @ q - rhs.  Removing the current
            # coordinate therefore gives the partial correlation
            # rho = rhs_j - sum_{k != j} G_jk q_k.
            rho = float(norm * old - gradient[index])
            alpha_i = float(alpha_q[index])
            beta_i = float(beta_q[index])
            target_i = float(target_q[index])
            left = float(
                np.clip(
                    (rho - alpha_i + beta_i) / norm,
                    0.0,
                    target_i,
                )
            )
            right = max(
                target_i,
                (rho - alpha_i - beta_i) / norm,
            )
            candidates = (0.0, target_i, left, float(right))
            best = old
            best_value = float("inf")
            for candidate in candidates:
                value = (
                    0.5 * norm * candidate * candidate
                    - rho * candidate
                    + alpha_i * candidate
                    + beta_i * abs(candidate - target_i)
                )
                if value < best_value:
                    best = candidate
                    best_value = value
            q[index] = best
            delta = best - old
            if abs(delta) > 0.0:
                gradient += gram[:, index] * delta
            max_change = max(max_change, abs(delta))
        iterations = iteration + 1
        if max_change <= float(tol) * max(1.0, float(np.max(np.abs(q)))):
            converged = True
            break

    coefficients = np.maximum(q / scales, 0.0)
    fitted = A.dot(coefficients)
    residual_physical = y - fitted
    contribution = coefficients * scales
    return coefficients, {
        "solver": "nonnegative_signal_lasso_gram_coordinate_descent",
        "objective": (
            "mean_squared_loss_plus_alpha_l1_plus_beta_shifted_l1"
        ),
        "alpha": float(alpha),
        "beta": float(beta),
        "alpha_ratio": float(alpha_ratio),
        "beta_ratio": float(beta_ratio),
        "iterations": int(iterations),
        "converged": bool(converged),
        "gram_megabytes": float(gram.nbytes / 1e6),
        "support_size": int(np.sum(coefficients > 1e-10)),
        "interaction_support_size": int(
            np.sum(coefficients[protected:] > 1e-10)
        ),
        "train_nrmse": float(
            np.linalg.norm(residual_physical)
            / max(np.linalg.norm(y), 1e-15)
        ),
        "design_megabytes": _sparse_storage_megabytes(A),
        "median_signal_target": float(
            np.median(physical_targets[protected:])
            if p > protected else 0.0
        ),
        "median_nonzero_contribution": float(
            np.median(contribution[protected:][contribution[protected:] > 1e-10])
            if np.any(contribution[protected:] > 1e-10) else 0.0
        ),
    }


def fit_signal_lasso(
    design: np.ndarray,
    target: np.ndarray,
    protected: int = 0,
    signal_targets: Optional[np.ndarray] = None,
    alpha_ratio: float = 0.05,
    beta_ratio: float = 0.02,
    max_iter: int = 600,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, Dict]:
    """Fit a nonnegative Signal-Lasso objective by coordinate descent.

    The fitted objective is the steady-state analogue of the reference
    Signal-Lasso formulation:

        0.5 * mean((target - design @ coef)^2)
        + alpha * sum(|coef_j|)
        + beta * sum(|coef_j - target_j|)

    The first ``protected`` columns are physical baseline parameters and are
    left unpenalized. ``signal_targets`` is expressed in physical coefficient
    units. For the high-order baseline it is estimated from an initial
    nonnegative joint fit, rather than from truth parameters.
    """
    A = (
        design.tocsr()
        if sparse.issparse(design)
        else np.asarray(design, dtype=float)
    )
    y = np.asarray(target, dtype=float).ravel()
    if A.ndim != 2:
        raise ValueError("design must be a two-dimensional array")
    if A.shape[0] != y.size:
        raise ValueError("design and target have incompatible row counts")
    if A.shape[1] == 0:
        return np.zeros(0, dtype=float), {
            "solver": "empty",
            "support_size": 0,
        }

    m, p = A.shape
    protected = int(np.clip(protected, 0, p))
    if sparse.issparse(A):
        if signal_targets is None:
            targets = np.zeros(p, dtype=float)
        else:
            targets = np.asarray(signal_targets, dtype=float).ravel()
            if targets.size != p:
                raise ValueError(
                    "signal_targets must have one value per design column"
                )
        return _fit_signal_lasso_sparse(
            A,
            y,
            protected,
            targets,
            alpha_ratio,
            beta_ratio,
            max_iter,
            tol,
        )

    scales = np.sqrt(np.mean(A * A, axis=0))
    scales = np.maximum(scales, 1e-12)
    Z = A / scales[None, :]
    norms = np.sum(Z * Z, axis=0) / max(m, 1)

    if signal_targets is None:
        physical_targets = np.zeros(p, dtype=float)
    else:
        physical_targets = np.asarray(signal_targets, dtype=float).ravel()
        if physical_targets.size != p:
            raise ValueError("signal_targets must have one value per design column")
        physical_targets = np.maximum(physical_targets, 0.0)
    physical_targets[:protected] = 0.0

    target_q = physical_targets * scales
    target_signal = target_q[protected:]
    positive_targets = target_signal[target_signal > 1e-12]
    if positive_targets.size:
        # The shifted-L1 term is intended for the interaction block. Using
        # the raw maximum correlation would let the protected r0/B columns
        # dominate the penalty scale and suppress all high-order terms.
        alpha_signal = float(np.median(positive_targets))
    else:
        alpha_signal = float(np.max(np.abs(Z.T @ y)) / max(m, 1))
    alpha_signal = max(alpha_signal, 1e-12)
    alpha = max(float(alpha_ratio), 0.0) * alpha_signal
    beta = max(float(beta_ratio), 0.0) * alpha_signal
    alpha_q = alpha / scales
    beta_q = beta / scales

    # q is the coefficient in the column-normalized design; coef=q/scales.
    q = np.zeros(p, dtype=float)
    residual = y.copy()
    converged = False
    iterations = 0

    for iteration in range(max(int(max_iter), 1)):
        max_change = 0.0
        for index in range(p):
            norm = float(norms[index])
            if norm <= 1e-15:
                continue
            old = float(q[index])
            column = Z[:, index]
            rho = float(column @ (residual + column * old) / max(m, 1))

            if index < protected:
                candidates = (max(0.0, rho / norm),)
            else:
                target_q_i = float(target_q[index])
                left = np.clip(
                    (rho - alpha_q[index] + beta_q[index]) / norm,
                    0.0,
                    target_q_i,
                )
                right = max(
                    target_q_i,
                    (rho - alpha_q[index] - beta_q[index]) / norm,
                )
                candidates = (0.0, target_q_i, float(left), float(right))

            best = old
            best_value = math_coordinate_objective(
                old, rho, norm, alpha_q[index] if index >= protected else 0.0,
                beta_q[index] if index >= protected else 0.0,
                target_q[index] if index >= protected else 0.0,
            )
            for candidate in candidates:
                value = math_coordinate_objective(
                    candidate,
                    rho,
                    norm,
                    alpha_q[index] if index >= protected else 0.0,
                    beta_q[index] if index >= protected else 0.0,
                    target_q[index] if index >= protected else 0.0,
                )
                if value < best_value - 1e-15:
                    best = candidate
                    best_value = value

            q[index] = best
            residual += column * (old - best)
            max_change = max(max_change, abs(best - old))

        iterations = iteration + 1
        if max_change <= float(tol) * max(1.0, float(np.max(np.abs(q)))):
            converged = True
            break

    coefficients = np.maximum(q / scales, 0.0)
    fitted = A @ coefficients
    residual_physical = y - fitted
    contribution = coefficients * scales
    return coefficients, {
        "solver": "nonnegative_signal_lasso_coordinate_descent",
        "objective": "mean_squared_loss_plus_alpha_l1_plus_beta_shifted_l1",
        "alpha": float(alpha),
        "beta": float(beta),
        "alpha_ratio": float(alpha_ratio),
        "beta_ratio": float(beta_ratio),
        "iterations": int(iterations),
        "converged": bool(converged),
        "support_size": int(np.sum(coefficients > 1e-10)),
        "interaction_support_size": int(
            np.sum(coefficients[protected:] > 1e-10)
        ),
        "train_nrmse": float(
            np.linalg.norm(residual_physical)
            / max(np.linalg.norm(y), 1e-15)
        ),
        "design_megabytes": float(A.nbytes / 1e6),
        "median_signal_target": float(
            np.median(physical_targets[protected:])
            if p > protected else 0.0
        ),
        "median_nonzero_contribution": float(
            np.median(contribution[protected:][contribution[protected:] > 1e-10])
            if np.any(contribution[protected:] > 1e-10) else 0.0
        ),
    }


def math_coordinate_objective(
    value: float,
    rho: float,
    norm: float,
    alpha: float,
    beta: float,
    target: float,
) -> float:
    """Coordinate objective up to a constant independent of ``value``."""
    return float(
        0.5 * norm * value * value
        - rho * value
        + alpha * value
        + beta * abs(value - target)
    )
