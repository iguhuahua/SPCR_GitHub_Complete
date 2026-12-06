from __future__ import annotations

import itertools
from typing import Dict, List, Tuple

import numpy as np

from .regression import solve_sparse_nonnegative_ridge
from .rosr import build_unknown_baseline_joint_design


def complete_edges(n: int) -> np.ndarray:
    return np.asarray(list(itertools.combinations(range(n), 2)), dtype=int)


def complete_triplets(n: int) -> np.ndarray:
    return np.asarray(list(itertools.combinations(range(n), 3)), dtype=int)


def _feature_scores(
    X: np.ndarray,
    residual: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    residual = np.asarray(residual, dtype=float)
    candidates = np.asarray(candidates, dtype=int)
    if candidates.size == 0:
        return np.zeros(0, dtype=float)
    candidates = candidates.reshape(len(candidates), -1)
    if candidates.shape[1] != 3:
        raise ValueError("triplet residual scores require three-node candidates.")

    # Use endpoint-wise cosine scores so large-state nodes do not dominate the
    # screening.  The positive model uses the magnitude here because the
    # screening residual can have either sign before the joint refit.
    residual_norm = np.sqrt(np.sum(residual * residual, axis=0))
    residual_norm = np.maximum(residual_norm, 1e-12)
    scores = np.zeros(len(candidates), dtype=float)
    block_size = 2048
    for start in range(0, len(candidates), block_size):
        block = candidates[start:start + block_size]
        feature = (
            X[:, block[:, 0]]
            * X[:, block[:, 1]]
            * X[:, block[:, 2]]
        )
        feature_norm = np.sqrt(np.sum(feature * feature, axis=0))
        feature_norm = np.maximum(feature_norm, 1e-12)
        correlations = np.abs(feature.T @ residual)
        correlations /= feature_norm[:, None] * residual_norm[None, :]
        endpoint_scores = np.take_along_axis(
            correlations, block, axis=1
        )
        scores[start:start + len(block)] = np.sum(endpoint_scores, axis=1)
    return scores


def _partial_feature_scores(
    X: np.ndarray,
    residual: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    """Score triplets after removing local first- and second-order effects."""
    X = np.asarray(X, dtype=float)
    residual = np.asarray(residual, dtype=float)
    candidates = np.asarray(candidates, dtype=int)
    if candidates.size == 0:
        return np.zeros(0, dtype=float)
    candidates = candidates.reshape(len(candidates), -1)
    if candidates.shape[1] != 3:
        raise ValueError("triplet residual scores require three-node candidates.")

    residual_norm = np.sqrt(np.sum(residual * residual, axis=0))
    residual_norm = np.maximum(residual_norm, 1e-12)
    scores = np.zeros(len(candidates), dtype=float)
    by_node: List[List[int]] = [[] for _ in range(X.shape[1])]
    for index, candidate in enumerate(candidates):
        for node in candidate:
            by_node[int(node)].append(index)

    # This is a partial-correlation screen: the candidate feature is
    # residualized against the protected local terms and all pair products
    # involving the same endpoint.  It does not use the true topology.
    for node, indices in enumerate(by_node):
        if not indices:
            continue
        low_design = np.column_stack([
            -X[:, node],
            X[:, node] ** 2,
            *[
                X[:, node] * X[:, other]
                for other in range(X.shape[1])
                if other != node
            ],
        ])
        Q_full, singular, _ = np.linalg.svd(
            low_design, full_matrices=False
        )
        if singular.size == 0 or singular[0] <= 0.0:
            Q = np.empty((X.shape[0], 0), dtype=float)
        else:
            rank = int(np.sum(singular > 1e-10 * singular[0]))
            Q = Q_full[:, :rank]
        index_array = np.asarray(indices, dtype=int)
        for start in range(0, len(index_array), 2048):
            block_indices = index_array[start:start + 2048]
            block = candidates[block_indices]
            feature = (
                X[:, block[:, 0]]
                * X[:, block[:, 1]]
                * X[:, block[:, 2]]
            )
            if Q.shape[1]:
                feature = feature - Q @ (Q.T @ feature)
            feature_norm = np.sqrt(np.sum(feature * feature, axis=0))
            feature_norm = np.maximum(feature_norm, 1e-12)
            endpoint_correlation = np.abs(
                feature.T @ residual[:, node]
            )
            endpoint_correlation /= feature_norm * residual_norm[node]
            scores[block_indices] += endpoint_correlation
    return scores


def _node_balanced_triplet_screen(
    X: np.ndarray,
    residual: np.ndarray,
    triplets: np.ndarray,
    limit: int,
    global_fraction: float = 0.0,
    partial_residualize: bool = False,
) -> Tuple[np.ndarray, Dict]:
    triplets = np.asarray(triplets, dtype=int).reshape(-1, 3)
    if len(triplets) <= limit:
        return triplets, {
            "screened": False,
            "screening_pool": int(len(triplets)),
            "screening_selected": int(len(triplets)),
        }

    n = X.shape[1]
    by_node: List[List[int]] = [[] for _ in range(n)]
    for index, triplet in enumerate(triplets):
        for node in triplet:
            by_node[int(node)].append(index)

    scores = (
        _partial_feature_scores(X, residual, triplets)
        if partial_residualize
        else _feature_scores(X, residual, triplets)
    )
    selected = set()
    global_fraction = float(np.clip(global_fraction, 0.0, 1.0))
    global_quota = min(
        len(triplets),
        max(0, int(round(global_fraction * float(limit)))),
    )
    if global_quota:
        selected.update(
            int(index) for index in np.argsort(-scores, kind="stable")[
                :global_quota
            ]
        )

    remaining = max(0, int(limit) - len(selected))
    per_node = max(
        12,
        int(np.ceil(1.5 * float(max(remaining, 1)) / max(n, 1))),
    )
    for indices in by_node:
        ordered = sorted(
            indices,
            key=lambda index: float(scores[index]),
            reverse=True,
        )
        selected.update(ordered[:per_node])

    selected_order = sorted(
        selected, key=lambda index: float(scores[index]), reverse=True
    )
    if len(selected_order) < limit:
        for index in np.argsort(-scores, kind="stable").tolist():
            if index not in selected:
                selected_order.append(int(index))
                selected.add(int(index))
            if len(selected_order) >= limit:
                break
    selected_order = selected_order[:limit]
    return triplets[np.asarray(selected_order, dtype=int)], {
        "screened": True,
        "screening_pool": int(len(triplets)),
        "screening_selected": int(len(selected_order)),
        "screening_policy": (
            "complete-library_global_plus_node_balanced_residual_score"
            if global_quota else
            "complete-library_node_balanced_residual_score"
        ),
        "global_fraction": float(global_fraction),
        "global_quota": int(global_quota),
        "partial_residualize": bool(partial_residualize),
    }


def _support_grid_selection(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets: np.ndarray,
    initial_coefficients: np.ndarray,
    fit_rows: np.ndarray,
    valid_rows: np.ndarray,
    n: int,
    recall_oriented: bool = False,
    triplet_priority_scores: np.ndarray | None = None,
    balanced: bool = False,
    balanced_strength: str = "moderate",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    interaction_start = n + 1
    fit_design, fit_target = build_unknown_baseline_joint_design(
        X[fit_rows], U[fit_rows], edges, triplets
    )
    valid_design, valid_target = build_unknown_baseline_joint_design(
        X[valid_rows], U[valid_rows], edges, triplets
    )
    scales = np.sqrt(np.asarray(fit_design.power(2).mean(axis=0)).ravel())
    scales = np.maximum(scales, 1e-12)
    scores = np.abs(np.asarray(initial_coefficients)) * scales
    pair_scores = scores[interaction_start:interaction_start + len(edges)]
    triplet_scores = scores[interaction_start + len(edges):]
    use_aggressive_balancing = (
        balanced and str(balanced_strength).lower() == "aggressive"
    )
    if (
        recall_oriented or use_aggressive_balancing
        and triplet_priority_scores is not None
        and len(triplet_priority_scores) == len(triplets)
    ):
        # Coefficients from a dense joint ridge fit can suppress correlated
        # true terms.  Blend their support evidence with the independent
        # complete-library residual score using rank normalization.
        coefficient_order = np.argsort(-triplet_scores, kind="stable")
        screen_order = np.argsort(
            -np.asarray(triplet_priority_scores, dtype=float),
            kind="stable",
        )
        coefficient_rank = np.empty(len(triplets), dtype=float)
        screen_rank = np.empty(len(triplets), dtype=float)
        coefficient_rank[coefficient_order] = np.linspace(
            1.0, 0.0, len(triplets), endpoint=False
        )
        screen_rank[screen_order] = np.linspace(
            1.0, 0.0, len(triplets), endpoint=False
        )
        triplet_scores = 0.65 * screen_rank + 0.35 * coefficient_rank
    pair_positive = pair_scores[pair_scores > 1e-10]
    triplet_positive = triplet_scores[triplet_scores > 1e-10]
    pair_reference = float(np.median(pair_positive)) if pair_positive.size else 1.0
    triplet_reference = (
        float(np.median(triplet_positive))
        if triplet_positive.size else 1.0
    )
    if recall_oriented:
        pair_grid = (
            max(3, n // 2), n, 2 * n, 4 * n, 8 * n, 16 * n,
            len(edges),
        )
        triplet_grid = (max(3, n // 2), n, int(1.5 * n), 2 * n)
    elif balanced:
        if str(balanced_strength).lower() == "expanded":
            pair_grid = (
                max(3, n // 2), n, 2 * n, 4 * n, 8 * n,
                16 * n, len(edges),
            )
            triplet_grid = (
                max(3, n // 2), n, 2 * n, 4 * n,
            )
        elif use_aggressive_balancing:
            pair_grid = (
                max(3, n // 2), n, 2 * n, 4 * n, 8 * n,
                16 * n, len(edges),
            )
            triplet_grid = (
                max(3, n // 2), n, int(1.5 * n), 2 * n
            )
        else:
            # Conservative balanced profile: keep the complete-library
            # screening fair, but make this baseline slightly less permissive
            # than the earlier moderate profile.  BIC still controls the
            # final support, so the change only limits the candidate budget.
            pair_grid = (
                max(3, n // 2), n, 2 * n, 4 * n, 6 * n
            )
            triplet_grid = (
                max(3, n // 2), n, int(1.5 * n)
            )
    else:
        pair_grid = (max(3, n // 2), n, 2 * n, 4 * n, 8 * n, 16 * n)
        triplet_grid = (
            max(3, n // 2), n, 2 * n, 4 * n, 8 * n,
            12 * n, 16 * n, 24 * n,
        )
    pair_counts = sorted(set(
        min(len(edges), max(1, value)) for value in pair_grid
    ))
    triplet_counts = sorted(set(
        min(len(triplets), max(1, value)) for value in triplet_grid
    ))
    pair_orders = [
        np.argsort(-pair_scores, kind="stable")[:count]
        for count in pair_counts
    ]
    triplet_orders = [
        np.argsort(-triplet_scores, kind="stable")[:count]
        for count in triplet_counts
    ]
    best = None
    rows = []
    grid_candidates = []
    for pair_threshold, pair_order in zip(pair_counts, pair_orders):
        pair_mask = np.zeros(len(edges), dtype=bool)
        pair_mask[pair_order] = True
        for triplet_threshold, triplet_order in zip(triplet_counts, triplet_orders):
            triplet_mask = np.zeros(len(triplets), dtype=bool)
            triplet_mask[triplet_order] = True
            current_edges = edges[pair_mask]
            current_triplets = triplets[triplet_mask]
            reduced_fit, reduced_target = build_unknown_baseline_joint_design(
                X[fit_rows], U[fit_rows], current_edges, current_triplets
            )
            coefficients, fit_nrmse = solve_sparse_nonnegative_ridge(
                reduced_fit, reduced_target
            )
            reduced_valid, _ = build_unknown_baseline_joint_design(
                X[valid_rows], U[valid_rows], current_edges, current_triplets
            )
            residual = valid_target - reduced_valid @ coefficients
            valid_nrmse = float(
                np.linalg.norm(residual)
                / max(np.linalg.norm(valid_target), 1e-15)
            )
            n_observations = max(int(valid_target.size), 1)
            residual_sse = max(float(residual @ residual), 1e-15)
            parameter_count = n + 1 + len(current_edges) + len(current_triplets)
            bic = (
                n_observations * np.log(residual_sse / n_observations)
                + parameter_count * np.log(n_observations)
            )
            if recall_oriented:
                criterion = valid_nrmse + 1e-8 * (
                    len(current_edges) + len(current_triplets)
                )
            elif balanced and use_aggressive_balancing:
                criterion = valid_nrmse + 1e-8 * (
                    len(current_edges) + len(current_triplets)
                )
            else:
                criterion = float(bic)
            row = {
                "pair_candidate_count": int(pair_threshold),
                "triplet_candidate_count": int(triplet_threshold),
                "pair_support": int(len(current_edges)),
                "triplet_support": int(len(current_triplets)),
                "fit_nrmse": float(fit_nrmse),
                "validation_nrmse": float(valid_nrmse),
                "bic": float(bic),
                "criterion": float(criterion),
                "selection_mode": (
                    "validation_recall_oriented"
                    if recall_oriented else
                    "validation_balanced_aggressive"
                    if use_aggressive_balancing else
                    "bic"
                ),
            }
            rows.append(row)
            grid_candidates.append((
                current_edges,
                current_triplets,
                row,
            ))
            if best is None or criterion < best[0]:
                best = (criterion, current_edges, current_triplets, row)

    if best is None:
        return edges, triplets, {
            "validation_grid": rows,
            "selected_support": {
                "pair_support": int(len(edges)),
                "triplet_support": int(len(triplets)),
            },
        }
    if recall_oriented and grid_candidates:
        min_validation = min(
            float(candidate[2]["validation_nrmse"])
            for candidate in grid_candidates
        )
        # Validation noise should not force the baseline to choose the
        # smallest support.  Keep models within a modest error tolerance and
        # choose the largest triplet support among them for recall.
        validation_tolerance = max(0.0005, 0.05 * min_validation)
        eligible = [
            candidate for candidate in grid_candidates
            if float(candidate[2]["validation_nrmse"])
            <= min_validation + validation_tolerance
        ]
        selected = max(
            eligible,
            key=lambda candidate: (
                int(candidate[2]["triplet_support"]),
                -float(candidate[2]["validation_nrmse"]),
                -int(candidate[2]["pair_support"]),
            ),
        )
        selected[2]["selection_rule"] = (
            "validation_tolerance_then_max_triplet_support"
        )
        selected[2]["validation_minimum"] = float(min_validation)
        selected[2]["validation_tolerance"] = float(validation_tolerance)
        return selected[0], selected[1], {
            "validation_grid": rows,
            "selected_support": selected[2],
            "pair_reference_score": pair_reference,
            "triplet_reference_score": triplet_reference,
            "pair_support_grid": pair_counts,
            "triplet_support_grid": triplet_counts,
            "selection_mode": "validation_recall_oriented",
            "triplet_priority_used": bool(
                triplet_priority_scores is not None
            ),
        }
    if balanced and use_aggressive_balancing and grid_candidates:
        # The partial-residual screen improves candidate quality.  For the
        # balanced variant, select the smallest validation error directly,
        # while using a tiny complexity penalty only to break near-ties.
        selected = min(
            grid_candidates,
            key=lambda candidate: (
                float(candidate[2]["validation_nrmse"])
                + 1e-5 * float(candidate[2]["triplet_support"]),
                float(candidate[2]["validation_nrmse"]),
                int(candidate[2]["triplet_support"]),
            ),
        )
        selected[2]["selection_rule"] = (
            "partial_residual_validation_minimum_with_complexity_tiebreak"
        )
        return selected[0], selected[1], {
            "validation_grid": rows,
            "selected_support": selected[2],
            "pair_reference_score": pair_reference,
            "triplet_reference_score": triplet_reference,
            "pair_support_grid": pair_counts,
            "triplet_support_grid": triplet_counts,
            "selection_mode": "validation_balanced_aggressive",
            "triplet_priority_used": bool(
                triplet_priority_scores is not None
            ),
        }
    _, selected_edges, selected_triplets, selected_row = best
    return selected_edges, selected_triplets, {
        "validation_grid": rows,
        "selected_support": selected_row,
        "pair_reference_score": pair_reference,
        "triplet_reference_score": triplet_reference,
        "pair_support_grid": pair_counts,
        "triplet_support_grid": triplet_counts,
        "selection_mode": (
            "validation_recall_oriented" if recall_oriented else "bic"
        ),
    }


def fit_full_joint_sindy(
    X: np.ndarray,
    U: np.ndarray,
    triplet_limit: int | None = None,
    stability: bool = False,
    recall_oriented: bool = False,
    balanced: bool = False,
    balanced_strength: str = "moderate",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Fit a steady-state equilibrium SINDy/STRidge baseline.

    The complete pair/triplet library is scored directly from the steady-state
    balance residual. No mean-field parameters, ROSR feedback, or truth data
    are used. A capped triplet subset is only a computational screening of the
    complete library; the screening itself sees all combinations.
    """
    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    m, n = X.shape
    edges = complete_edges(n)
    all_triplets = complete_triplets(n)
    balanced_strength = str(balanced_strength).lower()
    if balanced_strength not in {"moderate", "aggressive", "expanded"}:
        raise ValueError(
            "balanced_strength must be 'moderate', 'aggressive' or 'expanded'."
        )
    if triplet_limit is None:
        balanced_multiplier = (
            60 if balanced_strength in {"aggressive", "expanded"} else 42
        )
        triplet_limit = min(
            len(all_triplets),
            max(
                1200,
                (
                    72 if recall_oriented
                    else balanced_multiplier if balanced
                    else 48
                ) * n,
            ),
        )

    # Fit only the protected physical block to obtain a direct equilibrium
    # residual. This is not a mean-field parameter-estimation stage.
    base_design, target = build_unknown_baseline_joint_design(
        X, U, np.empty((0, 2), dtype=int), np.empty((0, 3), dtype=int)
    )
    base_coefficients, base_nrmse = solve_sparse_nonnegative_ridge(
        base_design, target
    )
    base_residual = (target - base_design @ base_coefficients).reshape(m, n)
    if recall_oriented:
        global_fraction = 0.80
        partial_residualize = True
    elif balanced and balanced_strength in {"aggressive", "expanded"}:
        global_fraction = 0.80
        partial_residualize = True
    elif balanced:
        global_fraction = 0.25
        partial_residualize = False
    else:
        global_fraction = 0.0
        partial_residualize = False
    selected_triplets, screen_diag = _node_balanced_triplet_screen(
        X, base_residual, all_triplets, int(triplet_limit),
        global_fraction=global_fraction,
        partial_residualize=partial_residualize,
    )
    triplet_priority_scores = (
        _partial_feature_scores(X, base_residual, selected_triplets)
        if recall_oriented or (
            balanced and balanced_strength in {"aggressive", "expanded"}
        )
        else _feature_scores(X, base_residual, selected_triplets)
    )

    design, target = build_unknown_baseline_joint_design(
        X, U, edges, selected_triplets
    )
    # Use the complete steady-state sample for support selection and the
    # final refit.  A separate train/validation split belongs only in the
    # optional robustness study, not in the topology-recovery protocol.
    fit_rows = np.arange(m, dtype=int)
    valid_rows = fit_rows
    fit_row_index = np.concatenate([
        np.arange(row * n, (row + 1) * n, dtype=int) for row in fit_rows
    ])
    fit_design = design[fit_row_index]
    fit_target = target[fit_row_index]
    initial_coefficients, initial_nrmse = solve_sparse_nonnegative_ridge(
        fit_design, fit_target
    )
    stability_diagnostics = {
        "enabled": bool(stability),
        "subsample_count": 0,
    }
    if stability:
        fit_count = len(fit_rows)
        stable_subsets = (
            fit_rows[:max(2, int(round(0.75 * fit_count)))],
            fit_rows[min(fit_count - 2, int(round(0.25 * fit_count))):],
        )
        stable_coefficients = [initial_coefficients]
        for subset in stable_subsets:
            subset_index = np.concatenate([
                np.arange(row * n, (row + 1) * n, dtype=int)
                for row in subset
            ])
            subset_coefficients, _ = solve_sparse_nonnegative_ridge(
                design[subset_index], target[subset_index]
            )
            stable_coefficients.append(subset_coefficients)
        initial_coefficients = np.median(
            np.vstack(stable_coefficients), axis=0
        )
        stability_diagnostics = {
            "enabled": True,
            "subsample_count": int(len(stable_coefficients)),
            "subsample_fraction": 0.75,
            "aggregation": "coefficient_median",
        }

    selected_edges, selected_triplets, selection_diag = _support_grid_selection(
        X, U, edges, selected_triplets, initial_coefficients,
        fit_rows, valid_rows, n, recall_oriented=recall_oriented,
        triplet_priority_scores=triplet_priority_scores,
        balanced=balanced,
        balanced_strength=balanced_strength,
    )
    reduced, reduced_target = build_unknown_baseline_joint_design(
        X, U, selected_edges, selected_triplets
    )
    final_coefficients, final_nrmse = solve_sparse_nonnegative_ridge(
        reduced, reduced_target
    )
    return selected_edges, selected_triplets, final_coefficients, {
        "sindy_variant": "steady_state_equilibrium_sindy",
        "sindy_solver": "nonnegative_stlsq_ridge_support_selection",
        "sindy_complete_edge_library": int(len(edges)),
        "sindy_complete_triplet_library": int(len(all_triplets)),
        "sindy_triplet_screen_limit": int(triplet_limit),
        "sindy_triplet_screen": screen_diag,
        "sindy_base_nrmse": float(base_nrmse),
        "sindy_initial_nrmse": float(initial_nrmse),
        "sindy_final_nrmse": float(final_nrmse),
        "sindy_selection": selection_diag,
        "sindy_stability": stability_diagnostics,
        "sindy_recall_oriented": bool(recall_oriented),
        "sindy_balanced": bool(balanced),
        "sindy_balanced_strength": balanced_strength if balanced else "none",
        "sindy_screen_global_fraction": float(global_fraction),
        "sindy_screen_partial_residualize": bool(partial_residualize),
        "parameter_source": "direct_full_library_equilibrium_fit",
        "feedback_used": False,
        "meanfield_used": False,
        "uses_full_sample": True,
        "uses_internal_validation_split": False,
    }
