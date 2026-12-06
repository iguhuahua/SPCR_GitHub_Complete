from __future__ import annotations
import copy
import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy import sparse
from scipy.optimize import minimize, nnls
from .config import ExperimentConfig, PhysicalConfig
from .meanfield import simple_high_order_meanfield_unknown_baseline
from .pair_stage import adjacency_from_condition, candidate_edges, candidate_triplets, infer_pair_stage, pair_scores_unknown_baseline
from .random_utils import spawn_trial_rngs
from .regression import absolute_pearson_vector, largest_gap_select, positive_ridge, prf1, safe_corr, solve_sparse_nonnegative_ridge
from .signal_lasso_baseline import fit_signal_lasso
from .sindy_baseline import _partial_feature_scores, fit_full_joint_sindy
from .rosr import build_unknown_baseline_joint_design, closed_loop_unknown_baseline, unified_rosr_unknown_baseline
from .steady_state import generate_unknown_baseline_data
from .topology import edge_set, generate_ground_truth, topology_statistics, triplet_array


def _empty_edges() -> np.ndarray:
    return np.empty((0, 2), dtype=int)


def _empty_triplets() -> np.ndarray:
    return np.empty((0, 3), dtype=int)


def _array_edges(value: np.ndarray) -> np.ndarray:
    return (
        np.asarray(value, dtype=int).reshape(-1, 2)
        if np.asarray(value).size
        else _empty_edges()
    )


def _array_triplets(value: np.ndarray) -> np.ndarray:
    return (
        np.asarray(value, dtype=int).reshape(-1, 3)
        if np.asarray(value).size
        else _empty_triplets()
    )


def _model_residual(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray:
    design, target = build_unknown_baseline_joint_design(X, U, edges, triplets)
    return np.asarray(target - design @ np.asarray(coefficients), dtype=float)


def _nrmse(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets: np.ndarray,
    coefficients: np.ndarray,
) -> float:
    residual = _model_residual(X, U, edges, triplets, coefficients)
    _, target = build_unknown_baseline_joint_design(X, U, edges, triplets)
    return float(np.linalg.norm(residual) / max(np.linalg.norm(target), 1e-15))


def _result(
    name: str,
    true_edges: Set[Tuple[int, int]],
    true_triplets: Set[frozenset],
    X_train: np.ndarray,
    U_train: np.ndarray,
    X_test: np.ndarray,
    U_test: np.ndarray,
    edges: np.ndarray,
    triplets: np.ndarray,
    coefficients: np.ndarray,
    elapsed: float,
    extra: Optional[Dict] = None,
) -> Dict:
    edges = _array_edges(edges)
    triplets = _array_triplets(triplets)
    predicted_edges = {tuple(int(v) for v in edge) for edge in edges.tolist()}
    predicted_triplets = {frozenset(int(v) for v in triplet) for triplet in triplets.tolist()}
    p2, r2, f2 = prf1(true_edges, predicted_edges)
    p3, r3, f3 = prf1(true_triplets, predicted_triplets)
    all_edges = {
        (i, j) for i in range(X_train.shape[1])
        for j in range(i + 1, X_train.shape[1])
    }
    all_triplets = {
        frozenset((i, j, k))
        for i in range(X_train.shape[1])
        for j in range(i + 1, X_train.shape[1])
        for k in range(j + 1, X_train.shape[1])
    }
    tp2 = len(true_edges & predicted_edges)
    fp2 = len(predicted_edges - true_edges)
    fn2 = len(true_edges - predicted_edges)
    tn2 = len(all_edges - true_edges - predicted_edges)
    tp3 = len(true_triplets & predicted_triplets)
    fp3 = len(predicted_triplets - true_triplets)
    fn3 = len(true_triplets - predicted_triplets)
    tn3 = len(all_triplets - true_triplets - predicted_triplets)
    coeff = np.asarray(coefficients, dtype=float)
    n = X_train.shape[1]
    pair_start = n + 1
    pair_weights = coeff[pair_start:pair_start + len(edges)]
    triplet_weights = coeff[pair_start + len(edges):pair_start + len(edges) + len(triplets)]
    record = {
        "method": name,
        "E2_hat": int(len(edges)),
        "E3_hat": int(len(triplets)),
        "precision_2": float(p2),
        "recall_2": float(r2),
        "f1_2": float(f2),
        "precision_3": float(p3),
        "recall_3": float(r3),
        "f1_3": float(f3),
        "TP_2": int(tp2),
        "TN_2": int(tn2),
        "FP_2": int(fp2),
        "FN_2": int(fn2),
        "TP_3": int(tp3),
        "TN_3": int(tn3),
        "FP_3": int(fp3),
        "FN_3": int(fn3),
        "r0_rmse": float(np.nan),
        "r0_corr": float(np.nan),
        "B_abs_error": float(np.nan),
        "sigma2_abs_error": float(np.nan),
        "sigma3_abs_error": float(np.nan),
        "train_nrmse": _nrmse(X_train, U_train, edges, triplets, coeff),
        "test_nrmse": _nrmse(X_test, U_test, edges, triplets, coeff),
        "elapsed_seconds": float(elapsed),
        "candidate_edges": int(len(edges)),
        "candidate_triplets": int(len(triplets)),
        "triplet_weight_median": float(
            np.median(triplet_weights[triplet_weights > 1e-10])
            if np.any(triplet_weights > 1e-10)
            else 0.0
        ),
        "pair_weight_median": float(
            np.median(pair_weights[pair_weights > 1e-10])
            if np.any(pair_weights > 1e-10)
            else 0.0
        ),
        "_edges": edges,
        "_triplets": triplets,
        "_coefficients": coeff,
    }
    if extra:
        record.update(extra)
    return record


def _attach_parameter_metrics(
    result: Dict,
    r0_true: np.ndarray,
    B_true: float,
    sigma2_true: float,
    sigma3_true: float,
) -> Dict:
    coeff = np.asarray(result["_coefficients"], dtype=float)
    n = len(r0_true)
    result["r0_rmse"] = float(np.sqrt(np.mean((coeff[:n] - r0_true) ** 2)))
    result["r0_corr"] = safe_corr(coeff[:n], r0_true)
    result["B_abs_error"] = float(abs(float(coeff[n]) - B_true))
    pair_weights = coeff[n + 1:n + 1 + result["E2_hat"]]
    triplet_weights = coeff[n + 1 + result["E2_hat"]:]
    result["sigma2_abs_error"] = float(
        abs(float(np.median(pair_weights[pair_weights > 1e-10])) - sigma2_true)
        if np.any(pair_weights > 1e-10)
        else abs(sigma2_true)
    )
    result["sigma3_abs_error"] = float(
        abs(float(np.median(triplet_weights[triplet_weights > 1e-10])) - sigma3_true)
        if np.any(triplet_weights > 1e-10)
        else abs(sigma3_true)
    )
    return result


def _fit_fixed_pair_weights(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    r0: np.ndarray,
    B: float,
) -> np.ndarray:
    edges = _array_edges(edges)
    weights = np.zeros(len(edges), dtype=float)
    base = -r0[None, :] * X + float(B) * X * X
    for index, (i, j) in enumerate(edges):
        values = []
        for node, other in ((int(i), int(j)), (int(j), int(i))):
            target = X[:, node] * U[:, node] - base[:, node]
            feature = (X[:, node] * X[:, other])[:, None]
            values.append(float(positive_ridge(feature, target, 1e-8)[0]))
        weights[index] = float(np.mean(values))
    return weights


def _fixed_low_residual(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    r0: np.ndarray,
    B: float,
    pair_weights: np.ndarray,
    node: int,
) -> np.ndarray:
    residual = X[:, node] * U[:, node] + r0[node] * X[:, node] - B * X[:, node] ** 2
    for (i, j), weight in zip(_array_edges(edges), np.asarray(pair_weights, dtype=float)):
        if node == int(i):
            residual = residual - weight * X[:, node] * X[:, int(j)]
        elif node == int(j):
            residual = residual - weight * X[:, node] * X[:, int(i)]
    return residual


def _triplet_by_node(triplets: np.ndarray, n: int) -> List[List[Tuple[int, int, int]]]:
    output = [[] for _ in range(n)]
    for triplet in _array_triplets(triplets):
        key = tuple(int(v) for v in triplet)
        for node in key:
            output[node].append(key)
    return output




def _global_triplet_shortlist(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets_pool: np.ndarray,
    r0: np.ndarray,
    B: float,
    pair_weights: np.ndarray,
    limit: int = 800,
) -> np.ndarray:
    triplets_pool = _array_triplets(triplets_pool)
    if len(triplets_pool) <= limit:
        return triplets_pool
    by_node = _triplet_by_node(triplets_pool, X.shape[1])
    scores: Dict[Tuple[int, int, int], List[float]] = {}
    for node, candidates in enumerate(by_node):
        if not candidates:
            continue
        dictionary = np.column_stack([
            X[:, i] * X[:, j] * X[:, k] for i, j, k in candidates
        ])
        residual = _fixed_low_residual(X, U, edges, r0, B, pair_weights, node)
        corr = absolute_pearson_vector(residual, dictionary)
        for key, value in zip(candidates, corr):
            scores.setdefault(key, []).append(float(value))
    if not scores:
        return _empty_triplets()

    # A purely global ranking over-represents nodes with many candidate
    # triplets. Keep a node-balanced high-correlation union first, then cap
    # it by the same global score. This improves candidate recall without
    # using truth labels or changing the regression objective.
    per_node = max(10, int(np.ceil(1.5 * float(limit) / max(X.shape[1], 1))))
    balanced: Set[Tuple[int, int, int]] = set()
    for candidates in by_node:
        ordered_local = sorted(
            candidates,
            key=lambda key: float(np.mean(scores[key])),
            reverse=True,
        )
        balanced.update(ordered_local[:per_node])
    ordered_balanced = sorted(
        balanced,
        key=lambda key: float(np.mean(scores[key])),
        reverse=True,
    )
    if len(ordered_balanced) < limit:
        global_order = sorted(
            scores,
            key=lambda key: float(np.mean(scores[key])),
            reverse=True,
        )
        seen = set(ordered_balanced)
        for key in global_order:
            if key not in seen:
                ordered_balanced.append(key)
                seen.add(key)
            if len(ordered_balanced) >= limit:
                break
    return np.asarray(
        sorted(ordered_balanced[:limit]), dtype=int
    ) if ordered_balanced else _empty_triplets()


def _partial_mf_triplet_shortlist(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets_pool: np.ndarray,
    r0: np.ndarray,
    B: float,
    pair_weights: np.ndarray,
    limit: int = 800,
) -> np.ndarray:
    """Mean-field candidate shortlist with local partial-residual scores."""
    pool = _array_triplets(triplets_pool)
    if len(pool) <= limit:
        return pool
    residual_matrix = np.column_stack([
        _fixed_low_residual(X, U, edges, r0, B, pair_weights, node)
        for node in range(X.shape[1])
    ])
    priority = _partial_feature_scores(X, residual_matrix, pool)
    order = np.argsort(-priority, kind="stable")
    selected = set(int(index) for index in order[:int(limit)])
    by_node = _triplet_by_node(pool, X.shape[1])
    key_to_index = {tuple(int(v) for v in key): index for index, key in enumerate(pool)}
    per_node = max(8, int(np.ceil(1.25 * float(limit) / max(X.shape[1], 1))))
    for candidates in by_node:
        local = sorted(candidates, key=lambda key: priority[key_to_index[tuple(key)]], reverse=True)
        selected.update(key_to_index[tuple(key)] for key in local[:per_node])
    selected_order = sorted(selected, key=lambda index: priority[index], reverse=True)[:int(limit)]
    return pool[np.asarray(selected_order, dtype=int)] if selected_order else _empty_triplets()


def _solve_joint_nnls(
    design,
    target: np.ndarray,
    max_iter: int = 300,
) -> Tuple[np.ndarray, float, Dict]:
    """Solve one nonnegative joint regression on the candidate design."""
    target = np.asarray(target, dtype=float).ravel()
    if design.shape[1] == 0:
        return np.zeros(0, dtype=float), 0.0, {
            "solver": "empty",
            "support_size": 0,
        }

    scales = np.sqrt(np.asarray(design.power(2).mean(axis=0)).ravel())
    scales = np.maximum(scales, 1e-12)
    normalized = design @ sparse.diags(1.0 / scales)
    if sparse.issparse(normalized):
        # The least-squares objective can be represented by a dense Gram
        # matrix whose dimension is the number of candidate terms, rather
        # than the potentially enormous number of observation rows.  This
        # avoids dense N=100 designs while retaining a high-accuracy NNLS
        # solve through the equivalent bounded quadratic problem.
        gram = (normalized.T @ normalized).toarray()
        gram = 0.5 * (gram + gram.T)
        rhs = np.asarray(normalized.T @ target).ravel()
        diagonal = np.maximum(np.diag(gram), 1e-12)
        initial = np.maximum(rhs / diagonal, 0.0)

        def objective(values):
            return float(
                0.5 * values @ (gram @ values) - rhs @ values
            )

        def gradient(values):
            return gram @ values - rhs

        sparse_result = minimize(
            objective,
            initial,
            jac=gradient,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * len(initial),
            options={
                "maxiter": max(500, int(max_iter)),
                "ftol": 1e-12,
                "gtol": 1e-8,
                "maxls": 40,
                "maxcor": 20,
            },
        )
        solution_x = np.maximum(np.asarray(sparse_result.x, dtype=float), 0.0)
        residual_norm = float(
            np.linalg.norm(
                np.asarray(target, dtype=float).ravel()
                - normalized @ solution_x
            )
        )
        solver_name = "scipy_lbfgsb_bounded_gram_nnls"
        iterations = int(sparse_result.nit or 0)
        projected_gradient = gradient(solution_x)
        at_lower_bound = solution_x <= 1e-10
        projected_gradient[at_lower_bound] = np.minimum(
            projected_gradient[at_lower_bound],
            0.0,
        )
        optimality = float(np.max(np.abs(projected_gradient)))
        dense_megabytes = float(gram.nbytes / 1e6)
    else:
        dense = np.asarray(normalized, dtype=float)
        solution_x, residual_norm = nnls(
            dense,
            target,
            maxiter=max(int(max_iter), 3 * dense.shape[1]),
        )
        solver_name = "scipy_nnls_active_set"
        iterations = 0
        optimality = float("nan")
        dense_megabytes = float(dense.nbytes / 1e6)
    coefficients = np.maximum(
        np.asarray(solution_x, dtype=float), 0.0
    ) / scales
    residual = target - design @ coefficients
    nrmse = float(np.linalg.norm(residual) / max(np.linalg.norm(target), 1e-15))
    return coefficients, nrmse, {
        "solver": solver_name,
        "residual_norm": float(residual_norm),
        "dense_design_megabytes": dense_megabytes,
        "sparse_design_megabytes": float(
            (
                normalized.data.nbytes
                + normalized.indices.nbytes
                + normalized.indptr.nbytes
            ) / 1e6
        ) if sparse.issparse(normalized) else 0.0,
        "iterations": iterations,
        "optimality": optimality,
        "support_size": int(np.sum(coefficients > 1e-10)),
    }


def _joint_nnls_balanced(
    X: np.ndarray,
    U: np.ndarray,
    edges_pool: np.ndarray,
    triplets_pool: np.ndarray,
    meanfield: Dict,
    triplet_support_factor: float = 1.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Full-sample NNLS with data-driven support ranking.

    The initial fit, support ranking, and final fit all use NNLS.  The
    support cap is a fixed data-independent size rule, not a validation
    result or a parameter copied from another method.
    """
    r0 = np.asarray(meanfield["r0_hat"], dtype=float)
    B = float(meanfield["B_hat"])
    edge_pool = _array_edges(edges_pool)
    pair_weights = _fit_fixed_pair_weights(X, U, edge_pool, r0, B)
    shortlist = _partial_mf_triplet_shortlist(
        X, U, edge_pool, triplets_pool, r0, B, pair_weights, limit=800
    )
    design, target = build_unknown_baseline_joint_design(
        X, U, edge_pool, shortlist
    )
    m, n = X.shape
    initial, initial_nrmse, initial_diag = _solve_joint_nnls(
        design, target
    )
    interaction_start = n + 1
    scales = np.sqrt(
        np.asarray(design[:, interaction_start:].power(2).mean(axis=0)).ravel()
    )
    scales = np.maximum(scales, 1e-12)
    raw_scores = np.abs(initial[interaction_start:]) * scales
    pair_scores = raw_scores[:len(edge_pool)]
    triplet_coeff_scores = raw_scores[len(edge_pool):]
    residual_matrix = np.column_stack([
        _fixed_low_residual(X, U, edge_pool, r0, B, pair_weights, node)
        for node in range(n)
    ])
    triplet_partial_scores = _partial_feature_scores(X, residual_matrix, shortlist)

    def rank(values):
        values = np.asarray(values, dtype=float)
        order = np.argsort(-values, kind="stable")
        ranks = np.empty(len(values), dtype=float)
        ranks[order] = np.linspace(1.0, 0.0, len(values), endpoint=False)
        return ranks

    triplet_scores = 0.70 * rank(triplet_partial_scores) + 0.30 * rank(triplet_coeff_scores)
    pair_count = min(len(edge_pool), max(3, 2 * n))
    triplet_count = min(
        len(shortlist), max(3, int(round(float(triplet_support_factor) * n)))
    )
    pair_order = np.argsort(-pair_scores, kind="stable")[:pair_count]
    triplet_order = np.argsort(-triplet_scores, kind="stable")[:triplet_count]
    selected_edges = edge_pool[pair_order]
    selected_triplets = shortlist[triplet_order]
    best_row = {
        "pair_support": int(len(selected_edges)),
        "triplet_support": int(len(selected_triplets)),
        "selection_rule": "full_sample_nnls_contribution_top_k",
    }
    reduced, reduced_target = build_unknown_baseline_joint_design(X, U, selected_edges, selected_triplets)
    final_coeff, final_nrmse, final_diag = _solve_joint_nnls(reduced, reduced_target)
    return selected_edges, selected_triplets, final_coeff, {
        "nnls_balanced_initial_nrmse": float(initial_nrmse),
        "nnls_balanced_final_nrmse": float(final_nrmse),
        "nnls_balanced_initial_solver": initial_diag,
        "nnls_balanced_final_solver": final_diag,
        "nnls_balanced_selected_support": best_row,
        "nnls_balanced_triplet_support_factor": float(triplet_support_factor),
        "nnls_balanced_grid": [],
        "triplet_shortlist": int(len(shortlist)),
        "parameter_source": "meanfield_plugin_unknown_parameters",
        "feedback_used": False,
        "uses_full_sample": True,
        "uses_internal_validation_split": False,
        "uses_signal_lasso": False,
        "support_selection": "partial_residual_full_sample_balanced",
    }


def _strict_joint_signal_lasso(
    X: np.ndarray,
    U: np.ndarray,
    edges_pool: np.ndarray,
    triplets_pool: np.ndarray,
    meanfield: Dict,
    triplet_shortlist_limit: Optional[int] = None,
    balanced: bool = False,
    balanced_triplet_support_factor: float = 1.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """One-shot direct high-order Signal-Lasso baseline.

    The mean-field result is used only for the common triplet candidate
    shortlist. The regression jointly estimates the unknown baseline
    parameters and both interaction orders. Signal Lasso's shifted L1 term is
    applied to interaction coefficients, while r0 and B remain protected.
    No ROSR feedback, closed-loop correction, truth information, NNLS
    initialization, or NNLS refit is used.
    """
    r0 = np.asarray(meanfield["r0_hat"], dtype=float)
    B = float(meanfield["B_hat"])
    if triplet_shortlist_limit is None:
        # Larger candidate coverage is affordable for N=50. For larger
        # systems keep the dense NNLS refit bounded.
        if X.shape[1] <= 50:
            triplet_shortlist_limit = 1200
        elif X.shape[1] <= 80:
            triplet_shortlist_limit = 800
        else:
            triplet_shortlist_limit = 500
    pair_weights = _fit_fixed_pair_weights(X, U, edges_pool, r0, B)
    shortlist = (
        _partial_mf_triplet_shortlist(
            X, U, edges_pool, triplets_pool, r0, B, pair_weights,
            limit=triplet_shortlist_limit
        )
        if balanced else _global_triplet_shortlist(
            X, U, edges_pool, triplets_pool, r0, B, pair_weights,
            limit=triplet_shortlist_limit
        )
    )
    design, target = build_unknown_baseline_joint_design(
        X, U, edges_pool, shortlist
    )
    n = X.shape[1]
    m = X.shape[0]
    fit_rows = np.arange(m, dtype=int)
    valid_rows = fit_rows
    row_index_fit = np.concatenate([
        np.arange(row * n, (row + 1) * n, dtype=int) for row in fit_rows
    ])
    row_index_valid = np.concatenate([
        np.arange(row * n, (row + 1) * n, dtype=int) for row in valid_rows
    ])
    fit_design = design[row_index_fit]
    valid_design = design[row_index_valid]
    fit_target = target[row_index_fit]
    valid_target = target[row_index_valid]

    # Estimate the shifted-L1 signal targets from marginal full-sample
    # correlations.  This keeps Signal-Lasso self-contained and avoids using
    # another regression solver to initialize or refit it.
    interaction_start = n + 1
    interaction_design = fit_design[:, interaction_start:]
    interaction_denominator = np.sum(
        np.asarray(interaction_design.power(2).sum(axis=0)).ravel()
    )
    marginal_interactions = np.maximum(
        np.asarray(interaction_design.T @ fit_target).ravel()
        / np.maximum(interaction_denominator, 1e-12),
        0.0,
    )
    initial_pairs = marginal_interactions[:len(edges_pool)]
    initial_triplets = marginal_interactions[len(edges_pool):]
    pair_positive = initial_pairs[initial_pairs > 1e-10]
    triplet_positive = initial_triplets[initial_triplets > 1e-10]
    pair_target = (
        float(np.median(pair_positive)) if pair_positive.size else 0.05
    )
    triplet_target = (
        float(np.median(triplet_positive))
        if triplet_positive.size else max(0.25 * pair_target, 1e-4)
    )
    signal_targets = np.zeros(design.shape[1], dtype=float)
    signal_targets[
        interaction_start:interaction_start + len(edges_pool)
    ] = pair_target
    signal_targets[interaction_start + len(edges_pool):] = triplet_target

    fit_coeff, signal_diag = fit_signal_lasso(
        fit_design,
        fit_target,
        protected=interaction_start,
        signal_targets=signal_targets,
        alpha_ratio=0.05,
        beta_ratio=0.02,
        # The initial fit is also allowed to converge.  The former 100
        # iteration cap often stopped while the interaction block was still
        # moving, which made the support ranking depend on the iteration
        # limit rather than on the fitted objective.
        max_iter=400 if balanced else 600,
        tol=1e-7 if balanced else 1e-8,
    )
    fit_scales = np.sqrt(
        np.asarray(fit_design.power(2).mean(axis=0)).ravel()
    )
    fit_scales = np.maximum(fit_scales, 1e-12)
    interaction_scores = np.abs(fit_coeff[interaction_start:]) * fit_scales[
        interaction_start:
    ]
    pair_scores = interaction_scores[:len(edges_pool)]
    triplet_scores = interaction_scores[len(edges_pool):]
    pair_order = np.argsort(-pair_scores, kind="stable")
    if balanced and len(shortlist):
        # In steady-state designs, the joint interaction columns are highly
        # collinear.  Use a fixed, truth-independent ranking that preserves
        # the partial-residual screening signal while retaining the
        # Signal-Lasso contribution as a tie-breaker.  This is the same type
        # of full-sample screening used by the balanced NNLS baseline, but
        # the coefficient fit remains Signal-Lasso.
        residual_matrix = np.column_stack([
            _fixed_low_residual(
                X, U, edges_pool, r0, B, pair_weights, node
            )
            for node in range(n)
        ])
        triplet_partial_scores = _partial_feature_scores(
            X, residual_matrix, shortlist
        )

        def _descending_rank(values: np.ndarray) -> np.ndarray:
            values = np.asarray(values, dtype=float)
            order = np.argsort(-values, kind="stable")
            ranks = np.empty(len(values), dtype=float)
            ranks[order] = np.linspace(
                1.0, 0.0, len(values), endpoint=False
            )
            return ranks

        triplet_order = np.argsort(
            -(
                0.80 * _descending_rank(triplet_partial_scores)
                + 0.20 * _descending_rank(triplet_scores)
            ),
            kind="stable",
        )
    else:
        triplet_order = np.argsort(-triplet_scores, kind="stable")
    if balanced:
        pair_count = min(len(edges_pool), max(3, 2 * n))
        triplet_count = min(
            len(shortlist),
            max(3, int(round(float(balanced_triplet_support_factor) * n))),
        )
    else:
        pair_count = len(edges_pool)
        triplet_count = len(shortlist)
    selected_edges = _array_edges(edges_pool)[pair_order[:pair_count]]
    selected_triplets = _array_triplets(shortlist)[triplet_order[:triplet_count]]
    best_row = {
        "pair_support": int(len(selected_edges)),
        "triplet_support": int(len(selected_triplets)),
        "selection_rule": (
            "full_sample_partial_residual_plus_signal_lasso_top_k"
            if balanced
            else "full_sample_signal_lasso_contribution_top_k"
        ),
    }

    selected_target = np.zeros(n + 1 + len(selected_edges) + len(selected_triplets))
    selected_target[n + 1:n + 1 + len(selected_edges)] = pair_target
    selected_target[n + 1 + len(selected_edges):] = triplet_target
    reduced, reduced_target = build_unknown_baseline_joint_design(
        X, U, selected_edges, selected_triplets
    )
    selected_coeff, final_signal_diag = fit_signal_lasso(
        reduced,
        reduced_target,
        protected=n + 1,
        signal_targets=selected_target,
        alpha_ratio=0.05,
        beta_ratio=0.02,
        max_iter=600,
    )
    reduced_residual = reduced_target - reduced @ selected_coeff
    reduced_nrmse = float(
        np.linalg.norm(reduced_residual) / max(np.linalg.norm(reduced_target), 1e-15)
    )
    return selected_edges, selected_triplets, selected_coeff, {
        "signal_lasso_initial_nrmse": float(signal_diag["train_nrmse"]),
        "signal_lasso_final_nrmse": reduced_nrmse,
        "signal_lasso_dense_design_megabytes": 0.0,
        "signal_lasso_sparse_design_megabytes": float(
            (
                fit_design.data.nbytes
                + fit_design.indices.nbytes
                + fit_design.indptr.nbytes
            ) / 1e6
        ),
        "signal_lasso_triplet_shortlist": int(len(shortlist)),
        "signal_lasso_triplet_shortlist_limit": int(triplet_shortlist_limit),
        "signal_lasso_shortlist_policy": "node_balanced_residual_correlation",
        "signal_lasso_pair_signal_target": float(pair_target),
        "signal_lasso_triplet_signal_target": float(triplet_target),
        "signal_lasso_solver": signal_diag,
        "signal_lasso_final_solver": final_signal_diag,
        "signal_lasso_final_refit_solver": final_signal_diag,
        "signal_lasso_final_refit_nrmse": float(reduced_nrmse),
        "signal_lasso_initial_solver": {
            "solver": "marginal_full_sample_signal_targets",
            "support_size": int(np.sum(marginal_interactions > 1e-10)),
        },
        "signal_lasso_validation_grid": [],
        "signal_lasso_selected_support": best_row,
        "signal_lasso_balanced_triplet_support_factor": float(
            balanced_triplet_support_factor
        ),
        "support_selection": (
            "full_sample_partial_residual_plus_signal_lasso_top_k"
            if balanced
            else "full_sample_signal_lasso_contribution_top_k"
        ),
        "balanced": bool(balanced),
        "parameter_source": "joint_unknown_parameter_fit",
        "feedback_used": False,
        "uses_full_sample": True,
        "uses_internal_validation_split": False,
        "uses_nnls_refit": False,
    }




def _prepare_trial(
    config: ExperimentConfig,
    physical: PhysicalConfig,
    topology: str,
    seed: int,
    train_fraction: float = 0.8,
) -> Dict:
    rng_topology, _, rng_state, rng_noise = spawn_trial_rngs(seed)
    adjacency_true, triplets_true_set = generate_ground_truth(
        topology=topology,
        n=config.n,
        mean_degree=config.mean_degree,
        e3_edge_ratio=config.e3_edge_ratio,
        rho3=config.rho3,
        rng=rng_topology,
        free_triplet_fraction=config.free_triplet_fraction,
        ws_rewire_prob=config.ws_rewire_prob,
        topology_data_dir=config.topology_data_dir,
    )
    triplets_true = triplet_array(triplets_true_set)
    data = generate_unknown_baseline_data(
        adjacency_true, triplets_true, config, physical, rng_state, rng_noise
    )
    X = np.asarray(data["X"], dtype=float)
    U = np.asarray(data["U"], dtype=float)
    if float(train_fraction) >= 1.0:
        split = len(X)
    else:
        split = max(2, min(len(X) - 1, int(round(len(X) * train_fraction))))
    meanfield = simple_high_order_meanfield_unknown_baseline(X[:split], U[:split], config)
    pair = infer_pair_stage(
        X[:split], U[:split], meanfield, config.n,
        config.b_grid_half_width, config.b_grid_step,
        config.pair_local_kappa, config.pair_mode,
    )
    edges_pool = candidate_edges(pair.A2_broad)
    triplets_pool = candidate_triplets(pair.A2_broad)
    return {
        "topology": topology,
        "seed": int(seed),
        "adjacency_true": adjacency_true,
        "triplets_true": triplets_true,
        "triplets_true_set": triplets_true_set,
        "data": data,
        "X_train": X[:split],
        "U_train": U[:split],
        # Figure 1 topology-recovery runs may intentionally use all available
        # steady states for support recovery.  In that protocol, reuse the
        # full data for the diagnostic prediction metric rather than creating
        # an empty test block.
        "X_test": X[split:] if split < len(X) else X,
        "U_test": U[split:] if split < len(X) else U,
        "meanfield": meanfield,
        "pair": pair,
        "edges_pool": edges_pool,
        "triplets_pool": triplets_pool,
        "true_edges": edge_set(adjacency_true),
        "topology_diag": topology_statistics(adjacency_true, triplets_true),
        "split": int(split),
    }


def run_method(
    name: str,
    trial: Dict,
    config: ExperimentConfig,
    physical: PhysicalConfig,
    feedback_parameter_enabled: bool = True,
    feedback_pair_fit_enabled: bool = False,
    feedback_pair_prior_strength: float = 0.0,
    feedback_structure_enabled: bool = True,
    terminal_refit_enabled: bool = True,
) -> Dict:
    if name not in ['Closed-loop', 'Full-Joint-HO-SINDy-Balanced', 'HO-NNLS-Balanced', 'HO-Signal-Lasso-Balanced']:
        raise ValueError("Method is outside the manuscript protocol: " + name)
    started = time.perf_counter()
    X = trial["X_train"]
    U = trial["U_train"]
    meanfield = trial["meanfield"]
    edges_pool = trial["edges_pool"]
    triplets_pool = trial["triplets_pool"]
    if name == "HO-NNLS-Balanced":
        edges, trips, coeff, diag = _joint_nnls_balanced(
            X, U, edges_pool, triplets_pool, meanfield
        )
        diag["baseline_alias"] = "HO-NNLS-Balanced"
        result = _result(
            name, trial["true_edges"], trial["triplets_true_set"],
            X, U, trial["X_test"], trial["U_test"],
            edges, trips, coeff, time.perf_counter() - started, diag
        )
        return _attach_parameter_metrics(
            result, trial["data"]["r0_true"], physical.B_true,
            physical.sigma2_true, physical.sigma3_true
        )
    if name == "HO-Signal-Lasso-Balanced":
        balanced_limit = 1200 if X.shape[1] <= 50 else 800
        edges, trips, coeff, diag = _strict_joint_signal_lasso(
            X, U, edges_pool, triplets_pool, meanfield,
            triplet_shortlist_limit=balanced_limit,
            balanced=True,
        )
        diag["baseline_alias"] = "HO-Signal-Lasso-Balanced"
        result = _result(
            name, trial["true_edges"], trial["triplets_true_set"],
            X, U, trial["X_test"], trial["U_test"],
            edges, trips, coeff, time.perf_counter() - started, diag
        )
        return _attach_parameter_metrics(
            result, trial["data"]["r0_true"], physical.B_true,
            physical.sigma2_true, physical.sigma3_true
        )
    if name == "Full-Joint-HO-SINDy-Balanced":
        edges, trips, coeff, diag = fit_full_joint_sindy(
            X, U, balanced=True, balanced_strength="moderate"
        )
        diag["baseline_alias"] = "Full-Joint-HO-SINDy-Balanced"
        result = _result(
            name, trial["true_edges"], trial["triplets_true_set"],
            X, U, trial["X_test"], trial["U_test"],
            edges, trips, coeff, time.perf_counter() - started, diag
        )
        return _attach_parameter_metrics(
            result, trial["data"]["r0_true"], physical.B_true,
            physical.sigma2_true, physical.sigma3_true
        )
    kwargs = {
        "X": X,
        "U": U,
        "edges": edges_pool,
        "triplets_pool": triplets_pool,
        "meanfield_scores": meanfield,
        "corr_c": config.rosr_corr_c,
        "project_candidate_scores": config.rosr_project_candidate_scores,
        "orthogonal_screening": config.rosr_orthogonal_screening,
        "local_kappa": config.rosr_local_kappa,
        "global_kappa": config.rosr_global_kappa,
        "min_end_consistency": config.rosr_min_ends,
        "max_soft_fraction": config.rosr_max_soft_fraction,
        "max_global_fraction": config.rosr_max_global_fraction,
        "min_confirmed_triplet_fraction": config.rosr_min_confirmed_triplet_fraction,
        "enable_global_residual_expansion": config.enable_global_residual_expansion,
        "mf_prior_strength": config.mf_prior_strength,
        "relative_coefficient_floor": config.rosr_relative_coef_floor,
    }
    if name == "Closed-loop":
        edges, trips, coeff, _, diag = closed_loop_unknown_baseline(
            edges_pool=kwargs.pop("edges"),
            max_iterations=config.closed_loop_max_iterations,
            parameter_tolerance=config.closed_loop_parameter_tolerance,
            topology_stable_rounds=config.closed_loop_topology_stable_rounds,
            feedback_damping=config.closed_loop_feedback_damping,
            feedback_pair_fit_enabled=feedback_pair_fit_enabled,
            feedback_pair_prior_strength=feedback_pair_prior_strength,
            residual_feedback_mix=config.closed_loop_residual_feedback_mix,
            final_refit_prior_strength=config.closed_loop_final_refit_prior_strength,
            triplet_vote_threshold=config.closed_loop_triplet_vote_threshold,
            feedback_parameter_enabled=feedback_parameter_enabled,
            feedback_structure_enabled=feedback_structure_enabled,
            terminal_refit_enabled=terminal_refit_enabled,
            **kwargs,
        )
        preterminal_edges = diag.pop("_preterminal_last_edges", None)
        preterminal_triplets = diag.pop("_preterminal_last_triplets", None)
        preterminal_coefficients = diag.pop("_preterminal_last_coefficients", None)
        terminal_support_edges = diag.pop("_terminal_support_edges", None)
        terminal_support_triplets = diag.pop("_terminal_support_triplets", None)
        iteration_supports = diag.pop("_iteration_supports", None)
        feedback_history = diag.pop("_feedback_history", None)
    else:
        raise ValueError("Unknown method: %s" % name)
    result = _result(
        name, trial["true_edges"], trial["triplets_true_set"],
        X, U, trial["X_test"], trial["U_test"],
        edges, trips, coeff, time.perf_counter() - started, diag
    )
    if name == "Closed-loop":
        if preterminal_edges is not None:
            result["_preterminal_edges"] = np.asarray(preterminal_edges, dtype=int)
        if preterminal_triplets is not None:
            result["_preterminal_triplets"] = np.asarray(
                preterminal_triplets, dtype=int
            )
        if preterminal_coefficients is not None:
            result["_preterminal_coefficients"] = np.asarray(
                preterminal_coefficients, dtype=float
            )
        if terminal_support_edges is not None:
            result["_terminal_support_edges"] = np.asarray(
                terminal_support_edges, dtype=int
            )
        if terminal_support_triplets is not None:
            result["_terminal_support_triplets"] = np.asarray(
                terminal_support_triplets, dtype=int
            )
        if iteration_supports is not None:
            result["_iteration_supports"] = iteration_supports
        if feedback_history is not None:
            result["_feedback_history"] = feedback_history
    return _attach_parameter_metrics(
        result, trial["data"]["r0_true"], physical.B_true,
        physical.sigma2_true, physical.sigma3_true
    )
