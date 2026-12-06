from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import nnls

PAIR_RIDGE = 1e-5
JOINT_RIDGE = 1e-7
GAP_MIN_RATIO = 5.0


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    if x.size < 2 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def normalize_dense_columns(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    scales = np.sqrt(np.mean(A * A, axis=0))
    scales = np.maximum(scales, 1e-12)
    return A / scales, scales


def ridge_nonnegative_dense(A: np.ndarray, y: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    if A.shape[1] == 0:
        return np.zeros(0, dtype=float)
    gram = A.T @ A
    rhs = A.T @ y
    gram.flat[:: gram.shape[0] + 1] += ridge
    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
    return np.maximum(np.asarray(coef, dtype=float), 0.0)


def robust_nonnegative_ridge(
    design: np.ndarray,
    target: np.ndarray,
    ridge: float = 1e-8,
    robust_iterations: int = 4,
    huber_delta: float = 1.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    A = np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float).ravel()
    An, scales = normalize_dense_columns(A)
    weights = np.ones(y.size, dtype=float)
    coef_n = np.zeros(An.shape[1], dtype=float)
    for _ in range(max(int(robust_iterations), 1)):
        sw = np.sqrt(np.maximum(weights, 1e-8))
        Aw = An * sw[:, None]
        yw = y * sw
        if ridge > 0.0:
            Aw = np.vstack([Aw, math.sqrt(ridge) * np.eye(Aw.shape[1])])
            yw = np.concatenate([yw, np.zeros(Aw.shape[1], dtype=float)])
        coef_n, _ = nnls(Aw, yw, maxiter=max(3 * Aw.shape[1], 1000))
        residual = y - An @ coef_n
        center = float(np.median(residual))
        mad = float(np.median(np.abs(residual - center)))
        scale = max(1.4826 * mad, float(np.std(residual)) * 0.10, 1e-12)
        cutoff = max(float(huber_delta), 0.5) * scale
        absolute = np.abs(residual - center)
        weights = np.ones_like(absolute)
        mask = absolute > cutoff
        weights[mask] = cutoff / np.maximum(absolute[mask], 1e-15)
    coef = coef_n / scales
    residual = y - A @ coef
    try:
        condition = float(np.linalg.cond(An))
    except np.linalg.LinAlgError:
        condition = math.inf
    return coef, {
        "nrmse": float(np.linalg.norm(residual) / max(np.linalg.norm(y), 1e-15)),
        "condition_number": condition,
        "robust_iterations": float(max(int(robust_iterations), 1)),
        "huber_delta": float(huber_delta),
        "median_final_weight": float(np.median(weights)),
        "minimum_final_weight": float(np.min(weights)),
    }


def positive_ridge(G: np.ndarray, y: np.ndarray, ridge: float = PAIR_RIDGE) -> np.ndarray:
    if G.shape[1] == 0:
        return np.zeros(0, dtype=float)
    gram = G.T @ G + ridge * np.eye(G.shape[1])
    rhs = G.T @ y
    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(G, y, rcond=None)
    return np.maximum(np.asarray(coef, dtype=float), 0.0)


def bic_stls_dense(
    design: np.ndarray,
    target: np.ndarray,
    kappa: float = 1.5,
    n_grid: int = 28,
    ridge: float = 1e-8,
    protected: int = 0,
    max_iter: int = 20,
) -> Tuple[np.ndarray, Dict[str, float]]:
    A = np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float)
    m, p = A.shape
    if p == 0:
        return np.zeros(0, dtype=float), {"bic": math.inf, "lambda": math.inf, "support_size": 0.0}

    An, scales = normalize_dense_columns(A)
    initial = ridge_nonnegative_dense(An, y, ridge)
    eligible = np.arange(protected, p, dtype=int)
    positive = initial[eligible][initial[eligible] > 1e-12]
    if positive.size == 0:
        coef = np.zeros(p, dtype=float)
        if protected > 0:
            coef[:protected] = ridge_nonnegative_dense(An[:, :protected], y, ridge)
        return coef / scales, {
            "bic": math.inf,
            "lambda": math.inf,
            "support_size": float(np.sum(coef > 1e-12)),
        }

    lower = max(float(np.quantile(positive, 0.02)) * 0.25, float(np.max(positive)) * 1e-5, 1e-12)
    upper = max(float(np.max(positive)) * 1.05, lower * 10.0)
    grid = np.concatenate(([0.0], np.geomspace(lower, upper, max(int(n_grid), 4))))
    best = None
    log_m = math.log(max(m, 2))

    for lam in grid:
        active = np.ones(p, dtype=bool)
        if lam > 0.0:
            active[eligible] = initial[eligible] >= lam
        active[:protected] = True
        for _ in range(max_iter):
            idx = np.flatnonzero(active)
            coef_n = np.zeros(p, dtype=float)
            if idx.size:
                coef_n[idx] = ridge_nonnegative_dense(An[:, idx], y, ridge)
            updated = active.copy()
            updated[eligible] = coef_n[eligible] >= lam
            updated[:protected] = True
            if np.array_equal(updated, active):
                break
            active = updated
        idx = np.flatnonzero(active)
        coef_n = np.zeros(p, dtype=float)
        if idx.size:
            coef_n[idx] = ridge_nonnegative_dense(An[:, idx], y, ridge)
        residual = y - An @ coef_n
        rss = max(float(residual @ residual), 1e-18)
        support_size = int(np.sum(coef_n > 1e-12))
        bic = m * math.log(rss / max(m, 1)) + kappa * support_size * log_m
        if best is None or bic < best[0]:
            best = (bic, float(lam), coef_n.copy(), rss, support_size)

    assert best is not None
    bic, lam, coef_n, rss, support_size = best
    return coef_n / scales, {
        "bic": float(bic),
        "lambda": float(lam),
        "rss": float(rss),
        "support_size": float(support_size),
    }


def solve_sparse_nonnegative_ridge(
    design: sparse.csr_matrix,
    target: np.ndarray,
    ridge: float = JOINT_RIDGE,
) -> Tuple[np.ndarray, float]:
    scales = np.sqrt(np.asarray(design.power(2).mean(axis=0)).ravel())
    scales = np.maximum(scales, 1e-12)
    normalized = design @ sparse.diags(1.0 / scales)
    gram = (normalized.T @ normalized).toarray()
    rhs = np.asarray(normalized.T @ target).ravel()
    gram.flat[:: gram.shape[0] + 1] += ridge
    try:
        coef_normalized = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef_normalized, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
    coef = np.maximum(np.asarray(coef_normalized, dtype=float), 0.0) / scales
    residual = target - design @ coef
    nrmse = float(np.linalg.norm(residual) / max(np.linalg.norm(target), 1e-15))
    return coef, nrmse


def largest_gap_select(values: np.ndarray, min_ratio: float = GAP_MIN_RATIO) -> Tuple[np.ndarray, Dict[str, float]]:
    values = np.asarray(values, dtype=float)
    positive_idx = np.flatnonzero(values > 1e-9)
    mask = np.zeros(values.size, dtype=bool)
    info: Dict[str, float] = {"positive_count": float(positive_idx.size)}
    if positive_idx.size == 0:
        info.update({"largest_gap_ratio": 0.0, "threshold": math.inf})
        return mask, info
    positive = values[positive_idx]
    if positive.size < 3:
        mask[positive_idx] = True
        info.update({"largest_gap_ratio": math.inf, "threshold": float(np.min(positive))})
        return mask, info
    order = np.argsort(positive)
    sorted_values = positive[order]
    gaps = np.diff(np.log(np.maximum(sorted_values, 1e-300)))
    gap_index = int(np.argmax(gaps))
    ratio = float(sorted_values[gap_index + 1] / max(sorted_values[gap_index], 1e-300))
    if ratio >= min_ratio:
        threshold = float(np.sqrt(sorted_values[gap_index] * sorted_values[gap_index + 1]))
    else:
        threshold = float(0.10 * np.median(positive))
    mask[positive_idx] = positive >= threshold
    info.update({
        "largest_gap_ratio": ratio,
        "lower": float(sorted_values[gap_index]),
        "upper": float(sorted_values[gap_index + 1]),
        "threshold": threshold,
        "selected_count": float(np.sum(mask)),
    })
    return mask, info


def orthogonal_residualize(low_design: np.ndarray, values: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    low = np.asarray(low_design, dtype=float)
    V = np.asarray(values, dtype=float)
    if low.shape[1] == 0:
        return V.copy()
    U, singular, _ = np.linalg.svd(low, full_matrices=False)
    if singular.size == 0 or singular[0] <= 0.0:
        return V.copy()
    rank = int(np.sum(singular > rcond * singular[0]))
    if rank == 0:
        return V.copy()
    Q = U[:, :rank]
    return V - Q @ (Q.T @ V)


def absolute_pearson_vector(target: np.ndarray, dictionary: np.ndarray) -> np.ndarray:
    y = np.asarray(target, dtype=float)
    G = np.asarray(dictionary, dtype=float)
    yc = y - np.mean(y)
    gc = G - np.mean(G, axis=0)
    denominator = np.sqrt(np.sum(yc * yc) * np.sum(gc * gc, axis=0))
    return np.divide(
        np.abs(yc @ gc),
        denominator,
        out=np.zeros(G.shape[1], dtype=float),
        where=denominator > 1e-15,
    )


def prf1(true_set: set, predicted_set: set) -> Tuple[float, float, float]:
    tp = len(true_set & predicted_set)
    precision = tp / len(predicted_set) if predicted_set else 0.0
    recall = tp / len(true_set) if true_set else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0.0 else 0.0
    return precision, recall, f1
