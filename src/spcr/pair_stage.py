from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .models import PairStage
from .regression import (
    PAIR_RIDGE,
    bic_stls_dense,
    largest_gap_select,
    positive_ridge,
    robust_nonnegative_ridge,
)

PAIR_CORE_POSTERIOR = 0.10
PAIR_BROAD_POSTERIOR = 0.50
PAIR_BROAD_REL = 0.40


def _logsumexp_two(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    maximum = np.maximum(a, b)
    return maximum + np.log(np.exp(a - maximum) + np.exp(b - maximum))


def fit_log_gmm2(values: np.ndarray, max_iter: int = 300) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < 2 or np.any(x <= 0.0):
        raise ValueError("双分量对数GMM至少需要两个正数。")
    z = np.log(x)
    variance0 = max(float(np.var(z)), 1e-4)
    initial_quantiles = [(0.10, 0.60), (0.15, 0.75), (0.25, 0.75), (0.30, 0.90), (0.40, 0.95)]
    best = None
    for q_low, q_high in initial_quantiles:
        means = np.asarray(np.quantile(z, [q_low, q_high]), dtype=float)
        variances = np.asarray([variance0, variance0], dtype=float)
        weights = np.asarray([0.5, 0.5], dtype=float)
        responsibility = np.full((z.size, 2), 0.5, dtype=float)
        for _ in range(max_iter):
            old_means = means.copy()
            old_weights = weights.copy()
            logp = np.empty((z.size, 2), dtype=float)
            for component in range(2):
                variance = max(float(variances[component]), 1e-6)
                logp[:, component] = (
                    math.log(max(float(weights[component]), 1e-12))
                    - 0.5 * math.log(2.0 * math.pi * variance)
                    - 0.5 * (z - means[component]) ** 2 / variance
                )
            normalizer = _logsumexp_two(logp[:, 0], logp[:, 1])
            responsibility[:, 0] = np.exp(logp[:, 0] - normalizer)
            responsibility[:, 1] = np.exp(logp[:, 1] - normalizer)
            mass = np.maximum(np.sum(responsibility, axis=0), 1e-8)
            weights = mass / z.size
            means = np.sum(responsibility * z[:, None], axis=0) / mass
            for component in range(2):
                centered = z - means[component]
                variances[component] = max(
                    float(np.sum(responsibility[:, component] * centered * centered) / mass[component]),
                    1e-6,
                )
            if np.max(np.abs(means - old_means)) < 1e-9 and np.max(np.abs(weights - old_weights)) < 1e-9:
                break
        logp = np.empty((z.size, 2), dtype=float)
        for component in range(2):
            variance = max(float(variances[component]), 1e-6)
            logp[:, component] = (
                math.log(max(float(weights[component]), 1e-12))
                - 0.5 * math.log(2.0 * math.pi * variance)
                - 0.5 * (z - means[component]) ** 2 / variance
            )
        normalizer = _logsumexp_two(logp[:, 0], logp[:, 1])
        likelihood = float(np.sum(normalizer))
        responsibility[:, 0] = np.exp(logp[:, 0] - normalizer)
        responsibility[:, 1] = np.exp(logp[:, 1] - normalizer)
        if best is None or likelihood > best[0]:
            best = (likelihood, means.copy(), weights.copy(), responsibility.copy())
    assert best is not None
    _, means_log, weights, posterior = best
    order = np.argsort(means_log)
    return np.exp(means_log[order]), weights[order], posterior[:, order]


def adjacency_from_condition(n: int, condition: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=int)
    cursor = 0
    for i in range(n):
        for j in range(i + 1, n):
            if bool(condition[cursor]):
                adjacency[i, j] = adjacency[j, i] = 1
            cursor += 1
    return adjacency


def pair_scores_unknown_baseline(X: np.ndarray, U: np.ndarray, r0_hat: np.ndarray, B: float) -> np.ndarray:
    n = X.shape[1]
    weights = np.zeros((n, n), dtype=float)
    for i in range(n):
        others = np.asarray([j for j in range(n) if j != i], dtype=int)
        design = X[:, i, None] * X[:, others]
        target = X[:, i] * U[:, i] + r0_hat[i] * X[:, i] - B * X[:, i] ** 2
        weights[i, others] = positive_ridge(design, target, PAIR_RIDGE)
    return np.asarray([
        0.5 * (weights[i, j] + weights[j, i])
        for i in range(n)
        for j in range(i + 1, n)
    ], dtype=float)


def pooled_unknown_baseline_pair_fit(
    X: np.ndarray,
    U: np.ndarray,
    adjacency: np.ndarray,
    robust_iterations: int = 3,
) -> Tuple[np.ndarray, float, float, float]:
    m, n = X.shape
    design = np.zeros((m * n, n + 2), dtype=float)
    row_base = np.arange(m, dtype=int) * n
    for node in range(n):
        design[row_base + node, node] = -X[:, node]
    design[:, n] = (X * X).reshape(-1)
    design[:, n + 1] = (X * (X @ adjacency.T)).reshape(-1)
    coef, diagnostics = robust_nonnegative_ridge(
        design,
        (X * U).reshape(-1),
        ridge=1e-8,
        robust_iterations=robust_iterations,
        huber_delta=1.5,
    )
    return coef[:n], float(coef[n]), float(coef[n + 1]), float(diagnostics["nrmse"])


def pair_stage_small_network(
    X: np.ndarray,
    U: np.ndarray,
    meanfield: Dict,
    b_half_width: float = 0.15,
    b_step: float = 0.01,
) -> PairStage:
    B_center = max(float(meanfield["B_hat"]), 0.05)
    r0_hat = np.asarray(meanfield["r0_hat"], dtype=float)
    lower = max(0.02, B_center - max(b_half_width, b_step))
    upper = B_center + max(b_half_width, b_step)
    B_grid = np.arange(lower, upper + 0.5 * b_step, b_step, dtype=float)
    score_matrix = np.vstack([
        pair_scores_unknown_baseline(X, U, r0_hat, float(B)) for B in B_grid
    ])
    scores = np.median(score_matrix, axis=0)
    positive = scores > 1e-7
    if int(np.sum(positive)) < 4:
        raise RuntimeError("二阶候选正分数过少。")
    means, mix_weights, posterior_positive = fit_log_gmm2(scores[positive])
    high = int(np.argmax(means))
    posterior = np.zeros_like(scores)
    posterior[positive] = posterior_positive[:, high]
    sigma_cluster = float(means[high])
    core_condition = posterior >= PAIR_CORE_POSTERIOR
    broad_condition = (
        (posterior >= PAIR_BROAD_POSTERIOR)
        | (scores >= PAIR_BROAD_REL * sigma_cluster)
        | core_condition
    )
    n = X.shape[1]
    A_core = adjacency_from_condition(n, core_condition)
    A_broad = adjacency_from_condition(n, broad_condition)
    min_edges = max(n, 3)
    if int(A_core.sum() // 2) < min_edges:
        order = np.argsort(-scores, kind="stable")
        fallback = np.zeros_like(scores, dtype=bool)
        fallback[order[:min_edges]] = True
        A_core = adjacency_from_condition(n, fallback)
    A_broad = np.maximum(A_broad, A_core)
    _, B_core, _, _ = pooled_unknown_baseline_pair_fit(X, U, A_core)
    _, B_broad, sigma2_selected, _ = pooled_unknown_baseline_pair_fit(X, U, A_broad)
    B_selected = 0.5 * (B_core + B_broad)
    return PairStage(
        B_grid=B_grid,
        score_matrix=score_matrix,
        median_scores=scores,
        posterior_high=posterior,
        component_means=np.asarray(means),
        component_weights=np.asarray(mix_weights),
        A2_core=A_core,
        A2_broad=A_broad,
        B_core=B_core,
        B_broad=B_broad,
        B_selected=B_selected,
        sigma2_selected=sigma2_selected,
    )


def pair_stage_large_network(X: np.ndarray, U: np.ndarray, local_kappa: float = 1.5) -> PairStage:
    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    _, n = X.shape
    directed_support = np.zeros((n, n), dtype=bool)
    directed_coef = np.zeros((n, n), dtype=float)
    local_B = np.zeros(n, dtype=float)
    for i in range(n):
        others = np.asarray([j for j in range(n) if j != i], dtype=int)
        design = np.column_stack([-X[:, i], X[:, i] ** 2, X[:, i, None] * X[:, others]])
        target = X[:, i] * U[:, i]
        coef, _ = bic_stls_dense(
            design,
            target,
            kappa=float(local_kappa),
            n_grid=10,
            ridge=1e-8,
            protected=2,
            max_iter=5,
        )
        local_B[i] = coef[1]
        directed_coef[i, others] = coef[2:]
        directed_support[i, others] = coef[2:] > 1e-10

    mutual = directed_support & directed_support.T
    score_values: List[float] = []
    mutual_pairs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if mutual[i, j]:
                mutual_pairs.append((i, j))
                score_values.append(0.5 * (directed_coef[i, j] + directed_coef[j, i]))
    if not mutual_pairs:
        raise RuntimeError("节点级BIC-STLS未形成互选二阶候选。")

    scores_mutual = np.asarray(score_values, dtype=float)
    core_mutual, gap_info = largest_gap_select(scores_mutual, min_ratio=1.8)
    if int(np.sum(core_mutual)) < max(n, 3):
        order = np.argsort(-scores_mutual, kind="stable")
        core_mutual = np.zeros_like(scores_mutual, dtype=bool)
        core_mutual[order[:min(max(n, 3), len(order))]] = True

    A_broad = np.zeros((n, n), dtype=int)
    A_core = np.zeros((n, n), dtype=int)
    for position, (i, j) in enumerate(mutual_pairs):
        A_broad[i, j] = A_broad[j, i] = 1
        if core_mutual[position]:
            A_core[i, j] = A_core[j, i] = 1

    all_pair_scores = np.zeros(n * (n - 1) // 2, dtype=float)
    all_pair_posterior = np.zeros_like(all_pair_scores)
    lookup = {pair: score for pair, score in zip(mutual_pairs, scores_mutual)}
    threshold = float(gap_info.get("threshold", 0.0))
    cursor = 0
    for i in range(n):
        for j in range(i + 1, n):
            value = float(lookup.get((i, j), 0.0))
            all_pair_scores[cursor] = value
            all_pair_posterior[cursor] = 1.0 if value >= threshold and value > 0 else 0.0
            cursor += 1

    B_selected = float(np.median(local_B))
    positive_core = scores_mutual[core_mutual]
    sigma2_selected = float(np.median(positive_core)) if positive_core.size else 0.0
    return PairStage(
        B_grid=np.asarray([B_selected]),
        score_matrix=all_pair_scores[None, :],
        median_scores=all_pair_scores,
        posterior_high=all_pair_posterior,
        component_means=np.asarray([0.0, sigma2_selected]),
        component_weights=np.asarray([1.0 - float(np.mean(core_mutual)), float(np.mean(core_mutual))]),
        A2_core=A_core,
        A2_broad=A_broad,
        B_core=B_selected,
        B_broad=B_selected,
        B_selected=B_selected,
        sigma2_selected=sigma2_selected,
    )


def infer_pair_stage(
    X: np.ndarray, U: np.ndarray, meanfield: Dict, n: int,
    b_half_width: float, b_step: float, local_kappa: float, pair_mode: str = "auto",
) -> PairStage:
    mode = pair_mode
    if mode == "auto":
        mode = "bic" if n >= 80 else "gmm"
    if mode == "bic":
        return pair_stage_large_network(X, U, local_kappa=local_kappa)
    if mode == "gmm":
        return pair_stage_small_network(X, U, meanfield, b_half_width=b_half_width, b_step=b_step)
    raise ValueError("pair_mode必须为auto、gmm或bic。")


def candidate_edges(adjacency_broad: np.ndarray) -> np.ndarray:
    n = adjacency_broad.shape[0]
    rows = [(i, j) for i in range(n) for j in range(i + 1, n) if adjacency_broad[i, j] == 1]
    return np.asarray(rows, dtype=int) if rows else np.empty((0, 2), dtype=int)


def candidate_triplets(adjacency_broad: np.ndarray) -> np.ndarray:
    import itertools

    n = adjacency_broad.shape[0]
    pool = set()
    for i in range(n):
        neighbors = np.flatnonzero(adjacency_broad[i])
        for j, k in itertools.combinations(neighbors, 2):
            pool.add(tuple(sorted((i, int(j), int(k)))))
    return np.asarray(sorted(pool), dtype=int) if pool else np.empty((0, 3), dtype=int)


def pair_score_rows(pair: PairStage) -> List[dict]:
    n = pair.A2_broad.shape[0]
    rows: List[dict] = []
    cursor = 0
    for i in range(n):
        for j in range(i + 1, n):
            rows.append({
                "node_i": i,
                "node_j": j,
                "median_score": float(pair.median_scores[cursor]),
                "posterior_high": float(pair.posterior_high[cursor]),
                "in_core": int(pair.A2_core[i, j]),
                "in_broad": int(pair.A2_broad[i, j]),
            })
            cursor += 1
    return rows
