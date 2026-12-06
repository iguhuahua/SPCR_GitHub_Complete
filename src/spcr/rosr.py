from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import sparse

from .regression import (
    GAP_MIN_RATIO,
    JOINT_RIDGE,
    absolute_pearson_vector,
    bic_stls_dense,
    largest_gap_select,
    orthogonal_residualize,
    solve_sparse_nonnegative_ridge,
)


def build_unknown_baseline_joint_design(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets: np.ndarray,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    m, n = X.shape
    rows: List[int] = []
    cols: List[int] = []
    values: List[float] = []
    base_rows = np.arange(m, dtype=int) * n

    for node in range(n):
        rr = base_rows + node
        rows.extend(rr.tolist())
        cols.extend([node] * m)
        values.extend((-X[:, node]).tolist())

    all_rows = np.arange(m * n, dtype=int)
    rows.extend(all_rows.tolist())
    cols.extend([n] * (m * n))
    values.extend((X * X).reshape(-1).tolist())

    column = n + 1
    for i, j in np.asarray(edges, dtype=int):
        feature = X[:, i] * X[:, j]
        for node in (i, j):
            rows.extend((base_rows + node).tolist())
            cols.extend([column] * m)
            values.extend(feature.tolist())
        column += 1

    for i, j, k in np.asarray(triplets, dtype=int):
        feature = X[:, i] * X[:, j] * X[:, k]
        for node in (i, j, k):
            rows.extend((base_rows + node).tolist())
            cols.extend([column] * m)
            values.extend(feature.tolist())
        column += 1

    design = sparse.csr_matrix(
        (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
        shape=(m * n, column),
    )
    return design, (X * U).reshape(-1)


def solve_nonnegative_ridge_with_prior(
    design: sparse.csr_matrix,
    target: np.ndarray,
    prior: np.ndarray,
    prior_strength: float = 0.0,
    ridge: float = JOINT_RIDGE,
    prior_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Joint nonnegative ridge fit with a soft terminal parameter prior."""
    prior_strength = max(float(prior_strength), 0.0)
    prior = np.asarray(prior, dtype=float).ravel()
    if design.shape[1] != prior.size:
        raise ValueError("prior length does not match the joint design.")

    scales = np.sqrt(np.asarray(design.power(2).mean(axis=0)).ravel())
    scales = np.maximum(scales, 1e-12)
    normalized = design @ sparse.diags(1.0 / scales)
    gram = (normalized.T @ normalized).toarray()
    rhs = np.asarray(normalized.T @ np.asarray(target, dtype=float)).ravel()
    if prior_mask is None:
        prior_weights = np.full(prior.size, prior_strength, dtype=float)
    else:
        prior_mask = np.asarray(prior_mask, dtype=float).ravel()
        if prior_mask.size != prior.size:
            raise ValueError("prior_mask length does not match the joint design.")
        prior_weights = prior_strength * np.clip(prior_mask, 0.0, 1.0)
    gram.flat[:: gram.shape[0] + 1] += max(float(ridge), 0.0) + prior_weights
    if np.any(prior_weights > 0.0):
        # beta_normalized = beta * scales, so the prior is transformed too.
        rhs += prior_weights * scales * prior
    try:
        coefficient_normalized = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coefficient_normalized, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
    coefficients = np.maximum(np.asarray(coefficient_normalized, dtype=float), 0.0) / scales
    residual = np.asarray(target, dtype=float) - design @ coefficients
    nrmse = float(np.linalg.norm(residual) / max(np.linalg.norm(target), 1e-15))
    return coefficients, nrmse


def unified_joint_refit_unknown_baseline(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets: np.ndarray,
    feedback_meanfield: Optional[Dict] = None,
    reference_edges: Optional[np.ndarray] = None,
    reference_triplets: Optional[np.ndarray] = None,
    reference_coefficients: Optional[np.ndarray] = None,
    prior_strength: float = 0.0,
) -> Tuple[np.ndarray, float, Dict]:
    """Explicit terminal refit after the final feedback update.

    The support is fixed by the closed-loop result. The corrected mean-field
    r0/B values and the latest interaction coefficients form a soft prior,
    while all coefficients are re-estimated together from the steady-state
    equation.
    """
    edges = (
        np.asarray(edges, dtype=int).reshape(-1, 2)
        if np.asarray(edges).size
        else np.empty((0, 2), dtype=int)
    )
    triplets = (
        np.asarray(triplets, dtype=int).reshape(-1, 3)
        if np.asarray(triplets).size
        else np.empty((0, 3), dtype=int)
    )
    design, target = build_unknown_baseline_joint_design(X, U, edges, triplets)
    n = X.shape[1]
    prior = np.zeros(n + 1 + len(edges) + len(triplets), dtype=float)

    if reference_coefficients is not None:
        reference_coefficients = np.asarray(reference_coefficients, dtype=float).ravel()
        reference_edges = (
            np.asarray(reference_edges, dtype=int).reshape(-1, 2)
            if reference_edges is not None and np.asarray(reference_edges).size
            else np.empty((0, 2), dtype=int)
        )
        reference_triplets = (
            np.asarray(reference_triplets, dtype=int).reshape(-1, 3)
            if reference_triplets is not None and np.asarray(reference_triplets).size
            else np.empty((0, 3), dtype=int)
        )
        expected = n + 1 + len(reference_edges) + len(reference_triplets)
        if reference_coefficients.size >= expected:
            prior[:n + 1] = reference_coefficients[:n + 1]
            pair_weights = reference_coefficients[n + 1:n + 1 + len(reference_edges)]
            triplet_weights = reference_coefficients[n + 1 + len(reference_edges):expected]
            pair_map = {
                tuple(sorted((int(i), int(j)))): float(weight)
                for (i, j), weight in zip(reference_edges, pair_weights)
            }
            triplet_map = {
                tuple(sorted((int(i), int(j), int(k)))): float(weight)
                for (i, j, k), weight in zip(reference_triplets, triplet_weights)
            }
            prior[n + 1:n + 1 + len(edges)] = [
                pair_map.get(tuple(sorted((int(i), int(j)))), 0.0)
                for i, j in edges
            ]
            prior[n + 1 + len(edges):] = [
                triplet_map.get(tuple(sorted((int(i), int(j), int(k)))), 0.0)
                for i, j, k in triplets
            ]

    if feedback_meanfield is not None:
        feedback_r0 = np.asarray(feedback_meanfield.get("r0_hat", []), dtype=float).ravel()
        if feedback_r0.size == n:
            prior[:n] = feedback_r0
        if "B_hat" in feedback_meanfield:
            prior[n] = float(feedback_meanfield["B_hat"])

    coefficients, nrmse = solve_nonnegative_ridge_with_prior(
        design, target, prior, prior_strength=prior_strength, ridge=JOINT_RIDGE
    )
    return coefficients, nrmse, {
        "terminal_unified_refit": True,
        "terminal_refit_prior_strength": float(prior_strength),
        "terminal_refit_support_edges": int(len(edges)),
        "terminal_refit_support_triplets": int(len(triplets)),
        "terminal_refit_parameter_prior_used": bool(feedback_meanfield is not None),
    }


def _model_residual_by_node(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets: np.ndarray,
    coefficients: np.ndarray,
) -> List[np.ndarray]:
    """按当前联合模型计算每个节点的稳态平衡残差。

    coefficients 与 build_unknown_baseline_joint_design 的列顺序一致：
    [r0_1, ..., r0_N, B, pair weights, triplet weights]。
    """
    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    edges = np.asarray(edges, dtype=int).reshape(-1, 2) if np.asarray(edges).size else np.empty((0, 2), dtype=int)
    triplets = np.asarray(triplets, dtype=int).reshape(-1, 3) if np.asarray(triplets).size else np.empty((0, 3), dtype=int)
    coefficients = np.asarray(coefficients, dtype=float).ravel()
    m, n = X.shape
    expected = n + 1 + len(edges) + len(triplets)
    if coefficients.size != expected:
        raise ValueError(
            f"联合模型系数长度{coefficients.size}与支持集需要的{expected}不一致。"
        )

    target = X * U
    r0 = coefficients[:n]
    B = float(coefficients[n])
    pair_weights = coefficients[n + 1:n + 1 + len(edges)]
    triplet_weights = coefficients[n + 1 + len(edges):]
    edge_by_node: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for (i, j), weight in zip(edges, pair_weights):
        edge_by_node[int(i)].append((int(j), float(weight)))
        edge_by_node[int(j)].append((int(i), float(weight)))
    triplet_by_node: List[List[Tuple[int, int, float]]] = [[] for _ in range(n)]
    for (i, j, k), weight in zip(triplets, triplet_weights):
        triplet_by_node[int(i)].append((int(j), int(k), float(weight)))
        triplet_by_node[int(j)].append((int(i), int(k), float(weight)))
        triplet_by_node[int(k)].append((int(i), int(j), float(weight)))

    residuals: List[np.ndarray] = []
    for node in range(n):
        prediction = (
            -r0[node] * X[:, node]
            + B * X[:, node] ** 2
        )
        for other, weight in edge_by_node[node]:
            prediction = prediction + weight * X[:, node] * X[:, other]
        for other_j, other_k, weight in triplet_by_node[node]:
            prediction = prediction + weight * X[:, node] * X[:, other_j] * X[:, other_k]
        residuals.append(target[:, node] - prediction)
    return residuals


def meanfield_feedback_from_joint(
    meanfield: Dict,
    coefficients: np.ndarray,
    n: int,
    edges: np.ndarray,
    triplets: np.ndarray,
    damping: float = 1.0,
) -> Dict:
    """把联合物理重估结果反馈成下一轮平均场状态。

    在无向无权、同阶共享作用强度的设定下，节点总二阶/三阶作用
    分别由参与该节点的边权/超边权求和得到。这里不把平均场结果锁死，
    而是用 damping 做软反馈，允许后续 ROSR 继续修正。
    """
    coefficients = np.asarray(coefficients, dtype=float).ravel()
    edges = np.asarray(edges, dtype=int).reshape(-1, 2) if np.asarray(edges).size else np.empty((0, 2), dtype=int)
    triplets = np.asarray(triplets, dtype=int).reshape(-1, 3) if np.asarray(triplets).size else np.empty((0, 3), dtype=int)
    if coefficients.size < n + 1 + len(edges) + len(triplets):
        raise ValueError("联合系数长度不足，无法进行平均场反馈。")

    damping = float(np.clip(damping, 0.0, 1.0))
    current = dict(meanfield)
    old_r0 = np.asarray(current.get("r0_hat", np.zeros(n)), dtype=float)
    old_theta2 = np.asarray(current.get("theta2", np.zeros(n)), dtype=float)
    old_theta3 = np.asarray(current.get("theta3", np.zeros(n)), dtype=float)
    old_B = float(current.get("B_hat", 0.0))
    r0_joint = coefficients[:n]
    B_joint = float(coefficients[n])
    pair_weights = coefficients[n + 1:n + 1 + len(edges)]
    triplet_weights = coefficients[n + 1 + len(edges):n + 1 + len(edges) + len(triplets)]

    theta2_joint = np.zeros(n, dtype=float)
    for (i, j), weight in zip(edges, pair_weights):
        theta2_joint[int(i)] += float(weight)
        theta2_joint[int(j)] += float(weight)
    theta3_joint = np.zeros(n, dtype=float)
    for i, j, k, weight in (
        (int(i), int(j), int(k), float(weight))
        for (i, j, k), weight in zip(triplets, triplet_weights)
    ):
        theta3_joint[i] += weight
        theta3_joint[j] += weight
        theta3_joint[k] += weight

    r0_new = (1.0 - damping) * old_r0 + damping * r0_joint
    theta2_new = (1.0 - damping) * old_theta2 + damping * theta2_joint
    theta3_new = (1.0 - damping) * old_theta3 + damping * theta3_joint
    B_new = (1.0 - damping) * old_B + damping * B_joint
    positive2 = theta2_new[theta2_new > 1e-12]
    positive3 = theta3_new[theta3_new > 1e-12]
    scale2 = float(np.mean(positive2)) if positive2.size else 1.0
    scale3 = float(np.mean(positive3)) if positive3.size else 1.0

    current.update({
        "r0_hat": r0_new,
        "B_hat": float(B_new),
        "theta2": theta2_new,
        "theta3": theta3_new,
        "relative_theta2": np.clip(theta2_new / max(scale2, 1e-12), 0.0, 4.0),
        "relative_theta3": np.clip(theta3_new / max(scale3, 1e-12), 0.0, 4.0),
        "feedback_source": "joint_physical_refit",
        "joint_r0_hat": r0_joint,
        "joint_B_hat": B_joint,
        "joint_theta2": theta2_joint,
        "joint_theta3": theta3_joint,
    })
    return current


def _relative_parameter_delta(previous: Dict, current: Dict) -> float:
    values = [
        np.asarray(previous.get("r0_hat", []), dtype=float),
        np.asarray(current.get("r0_hat", []), dtype=float),
        np.asarray(previous.get("theta2", []), dtype=float),
        np.asarray(current.get("theta2", []), dtype=float),
        np.asarray(previous.get("theta3", []), dtype=float),
        np.asarray(current.get("theta3", []), dtype=float),
        np.asarray([previous.get("B_hat", 0.0)], dtype=float),
        np.asarray([current.get("B_hat", 0.0)], dtype=float),
    ]
    numerator = max(
        float(np.linalg.norm(values[i] - values[i + 1]))
        for i in (0, 2, 4, 6)
    )
    denominator = max(
        1.0,
        *(float(np.linalg.norm(values[i])) for i in (1, 3, 5, 7)),
    )
    return numerator / denominator


def unified_rosr_unknown_baseline(
    X: np.ndarray,
    U: np.ndarray,
    edges: np.ndarray,
    triplets_pool: np.ndarray,
    meanfield_scores: Dict,
    corr_c: float = 0.0,
    local_kappa: float = 0.0,
    global_kappa: float = 1.5,
    min_end_consistency: int = 2,
    max_soft_fraction: float = 0.25,
    max_global_fraction: float = 0.50,
    min_confirmed_triplet_fraction: float = 0.0,
    enable_global_residual_expansion: bool = False,
    mf_prior_strength: float = 1.0,
    relative_coefficient_floor: float = 0.10,
    residual_feedback_mix: float = 0.35,
    current_edges: Optional[np.ndarray] = None,
    current_triplets: Optional[np.ndarray] = None,
    current_coefficients: Optional[np.ndarray] = None,
    use_feedback_parameters_for_pair_fit: bool = False,
    feedback_pair_prior_strength: float = 0.0,
    use_feedback_parameters_for_residual: bool = False,
    project_candidate_scores: bool = True,
    orthogonal_screening: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Dict]:
    m, n = X.shape
    degree = np.bincount(np.asarray(edges, dtype=int).reshape(-1), minlength=n).astype(float)
    degree_mean = float(np.mean(degree)) if degree.size else 0.0
    degree_cv = float(np.std(degree) / degree_mean) if degree_mean > 0 else 0.0
    heterogeneous = degree_cv >= 0.45
    effective_corr_c = float(corr_c) if corr_c > 0 else (0.60 if heterogeneous else 0.50)
    effective_local_kappa = float(local_kappa) if local_kappa > 0 else (1.00 if heterogeneous else 0.80)

    relative_theta3 = np.asarray(meanfield_scores.get("relative_theta3", np.ones(n)), dtype=float)
    if relative_theta3.size != n:
        relative_theta3 = np.ones(n)

    pair_design, pair_target = build_unknown_baseline_joint_design(
        X, U, edges, np.empty((0, 3), dtype=int)
    )
    edge_start = n + 1
    parameter_source = "joint_pair_fit"
    if (
        use_feedback_parameters_for_pair_fit
        and np.asarray(meanfield_scores.get("r0_hat", [])).size == n
        and "B_hat" in meanfield_scores
    ):
        feedback_r0 = np.asarray(meanfield_scores["r0_hat"], dtype=float).ravel()
        feedback_B = float(meanfield_scores["B_hat"])
        fixed_parameter_coefficients = np.concatenate(
            (feedback_r0, np.asarray([feedback_B], dtype=float))
        )
        edge_design = pair_design[:, edge_start:]
        edge_target = pair_target - pair_design[:, :edge_start] @ fixed_parameter_coefficients
        if edge_design.shape[1]:
            edge_coef, pair_nrmse = solve_sparse_nonnegative_ridge(
                edge_design, edge_target, JOINT_RIDGE
            )
        else:
            edge_coef = np.empty(0, dtype=float)
            pair_nrmse = float(
                np.linalg.norm(edge_target) / max(np.linalg.norm(pair_target), 1e-15)
            )
        pair_coef = np.concatenate((fixed_parameter_coefficients, edge_coef))
        parameter_source = "feedback_state_conditioned_pair_fit"
    elif (
        float(feedback_pair_prior_strength) > 0.0
        and np.asarray(meanfield_scores.get("r0_hat", [])).size == n
        and "B_hat" in meanfield_scores
    ):
        feedback_r0 = np.asarray(meanfield_scores["r0_hat"], dtype=float).ravel()
        feedback_B = float(meanfield_scores["B_hat"])
        pair_prior = np.zeros(pair_design.shape[1], dtype=float)
        pair_prior[:edge_start] = np.concatenate(
            (feedback_r0, np.asarray([feedback_B], dtype=float))
        )
        pair_prior_mask = np.zeros(pair_design.shape[1], dtype=float)
        pair_prior_mask[:edge_start] = 1.0
        pair_coef, pair_nrmse = solve_nonnegative_ridge_with_prior(
            pair_design,
            pair_target,
            pair_prior,
            prior_strength=float(feedback_pair_prior_strength),
            ridge=JOINT_RIDGE,
            prior_mask=pair_prior_mask,
        )
        parameter_source = "feedback_state_soft_prior_pair_fit"
    else:
        pair_coef, pair_nrmse = solve_sparse_nonnegative_ridge(
            pair_design, pair_target, JOINT_RIDGE
        )
    pair_mask, pair_gap = largest_gap_select(
        pair_coef[edge_start:], min_ratio=(1.8 if n >= 80 else GAP_MIN_RATIO)
    )
    selected_edges = edges[pair_mask]
    persisted_edges: Set[Tuple[int, int]] = set()
    if current_edges is not None:
        persisted_edges = {
            tuple(sorted((int(edge[0]), int(edge[1]))))
            for edge in np.asarray(current_edges, dtype=int).reshape(-1, 2)
        }
        selected_edge_set = {
            tuple(sorted((int(edge[0]), int(edge[1]))))
            for edge in selected_edges
        }
        selected_edge_set.update(persisted_edges)
        selected_edges = np.asarray(sorted(selected_edge_set), dtype=int)
    selected_pair_coef = pair_coef[edge_start:][pair_mask]
    edge_weights = {
        tuple(sorted((int(edge[0]), int(edge[1])))): float(weight)
        for edge, weight in zip(edges[pair_mask], selected_pair_coef)
    }
    for edge in persisted_edges:
        edge_weights.setdefault(edge, 0.0)

    pair_r0 = np.asarray(pair_coef[:n], dtype=float)
    pair_B = float(pair_coef[n])
    feedback_r0: Optional[np.ndarray] = None
    feedback_B: Optional[float] = None
    residual_parameter_source = "pair_joint_fit"
    if (
        use_feedback_parameters_for_residual
        and np.asarray(meanfield_scores.get("r0_hat", [])).size == n
        and "B_hat" in meanfield_scores
    ):
        feedback_r0 = np.asarray(meanfield_scores["r0_hat"], dtype=float).ravel()
        feedback_B = float(meanfield_scores["B_hat"])
        residual_parameter_source = "adaptive_feedback_state_for_residual"
    feedback_mix_values: List[float] = []

    geometry_set = {tuple(int(v) for v in triplet) for triplet in np.asarray(triplets_pool, dtype=int)}
    persisted_triplets: Set[Tuple[int, int, int]] = set()
    if current_triplets is not None:
        persisted_triplets = {
            tuple(sorted(int(v) for v in triplet))
            for triplet in np.asarray(current_triplets, dtype=int).reshape(-1, 3)
        }
        geometry_set.update(persisted_triplets)
    geometry_by_node: List[List[Tuple[int, int, int]]] = [[] for _ in range(n)]
    for triplet in geometry_set:
        for node in triplet:
            geometry_by_node[node].append(triplet)

    local_supports: List[Set[Tuple[int, int, int]]] = []
    local_score_maps: List[Dict[Tuple[int, int, int], float]] = []
    local_diagnostics: List[Dict] = []
    local_selection_rows: List[Dict] = []
    expanded_library_union: Set[Tuple[int, int, int]] = set(geometry_set)
    previous_residuals: Optional[List[np.ndarray]] = None
    if (
        current_coefficients is not None
        and current_edges is not None
        and current_triplets is not None
    ):
        current_edges_array = (
            np.asarray(current_edges, dtype=int).reshape(-1, 2)
            if np.asarray(current_edges).size
            else np.empty((0, 2), dtype=int)
        )
        current_triplets_array = (
            np.asarray(current_triplets, dtype=int).reshape(-1, 3)
            if np.asarray(current_triplets).size
            else np.empty((0, 3), dtype=int)
        )
        previous_residuals = _model_residual_by_node(
            X,
            U,
            current_edges_array,
            current_triplets_array,
            np.asarray(current_coefficients, dtype=float),
        )

    for node in range(n):
        target_i = X[:, node] * U[:, node]
        node_r0 = float(pair_r0[node])
        node_B = float(pair_B)
        if feedback_r0 is not None and feedback_B is not None:
            edge_term = np.zeros(m, dtype=float)
            for (a, b), weight in edge_weights.items():
                if node == a:
                    edge_term += float(weight) * X[:, node] * X[:, b]
                elif node == b:
                    edge_term += float(weight) * X[:, node] * X[:, a]
            pair_prediction = (
                -node_r0 * X[:, node]
                + node_B * X[:, node] ** 2
                + edge_term
            )
            pair_residual = target_i - pair_prediction
            candidate_scores = []
            candidate_mixes = np.linspace(0.0, 0.50, 6)
            for mix in candidate_mixes:
                candidate_r0 = (
                    (1.0 - mix) * float(pair_r0[node])
                    + mix * float(feedback_r0[node])
                )
                candidate_B = (
                    (1.0 - mix) * float(pair_B)
                    + mix * float(feedback_B)
                )
                prediction = (
                    -candidate_r0 * X[:, node]
                    + candidate_B * X[:, node] ** 2
                    + edge_term
                )
                candidate_residual = target_i - prediction
                candidate_scores.append(
                    float(np.median(np.abs(candidate_residual)))
                )
            best_index = int(np.argmin(candidate_scores))
            best_mix = float(candidate_mixes[best_index])
            if candidate_scores[best_index] <= candidate_scores[0] * 1.001:
                node_r0 = (
                    (1.0 - best_mix) * float(pair_r0[node])
                    + best_mix * float(feedback_r0[node])
                )
                node_B = (
                    (1.0 - best_mix) * float(pair_B)
                    + best_mix * float(feedback_B)
                )
            else:
                best_mix = 0.0
            feedback_mix_values.append(best_mix)
        low_columns: List[np.ndarray] = [-X[:, node], X[:, node] ** 2]
        low_coefficients: List[float] = [
            node_r0,
            node_B,
        ]
        for (a, b), weight in edge_weights.items():
            if node == a or node == b:
                other = b if node == a else a
                low_columns.append(X[:, node] * X[:, other])
                low_coefficients.append(weight)
        low_design = np.column_stack(low_columns)
        pair_only_residual = target_i - low_design @ np.asarray(low_coefficients)
        residual_i = pair_only_residual
        residual_source = "pair_only_refit"

        # 在闭环迭代中，优先使用上一轮完整联合模型构造残差。
        # 这样 ROSR 识别的是当前模型尚未解释的结构，而不是每轮重新
        # 从一个独立的 pair-only 模型开始，避免退化为简单两阶段串联。
        if (
            current_coefficients is not None
            and current_edges is not None
            and current_triplets is not None
        ):
            assert previous_residuals is not None
            mix = float(np.clip(residual_feedback_mix, 0.0, 1.0))
            if mix > 0.0:
                residual_i = (1.0 - mix) * pair_only_residual + mix * previous_residuals[node]
                residual_source = f"blended_pair_previous_joint_{mix:.2f}"

        geometry_triplets = np.asarray(sorted(geometry_by_node[node]), dtype=int)
        selected_triplet_list: List[Tuple[int, int, int]] = [
            triplet for triplet in sorted(persisted_triplets) if node in triplet
        ]
        selected_corr_list: List[float] = [1.0] * len(selected_triplet_list)
        tau_geometry = 0.0
        expansion_selected = 0

        if geometry_triplets.size:
            geometry_dictionary = np.column_stack([
                X[:, i] * X[:, j] * X[:, k] for i, j, k in geometry_triplets
            ])
            if orthogonal_screening and project_candidate_scores:
                # Rank candidates in the same low-order-orthogonal space as the sparse fit.
                projected = orthogonal_residualize(
                    low_design, np.column_stack((residual_i, geometry_dictionary))
                )
                geometry_corr = absolute_pearson_vector(projected[:, 0], projected[:, 1:])
            else:
                geometry_corr = absolute_pearson_vector(residual_i, geometry_dictionary)
            tau_geometry = effective_corr_c * math.sqrt(
                2.0 * math.log(max(geometry_dictionary.shape[1], 2)) / max(m, 1)
            )
            indices = np.flatnonzero(geometry_corr > tau_geometry)
            cap = max(10, min(int(max_soft_fraction * m), geometry_dictionary.shape[1]))
            ranking = np.argsort(-geometry_corr, kind="stable")
            if indices.size > cap:
                indices = ranking[:cap]
            elif indices.size == 0:
                indices = ranking[:min(5, geometry_dictionary.shape[1])]
            for position in indices:
                selected_triplet_list.append(tuple(int(v) for v in geometry_triplets[position]))
                selected_corr_list.append(float(geometry_corr[position]))

        if enable_global_residual_expansion:
            others = [value for value in range(n) if value != node]
            non_geometry = [
                tuple(sorted((node, j, k)))
                for j, k in itertools.combinations(others, 2)
                if tuple(sorted((node, j, k))) not in geometry_set
            ]
            if non_geometry:
                expansion_triplets = np.asarray(non_geometry, dtype=int)
                expansion_dictionary = np.column_stack([
                    X[:, i] * X[:, j] * X[:, k] for i, j, k in expansion_triplets
                ])
                expansion_corr = absolute_pearson_vector(residual_i, expansion_dictionary)
                tau_expansion = 1.25 * effective_corr_c * math.sqrt(
                    2.0 * math.log(max(expansion_dictionary.shape[1], 2)) / max(m, 1)
                )
                indices = np.flatnonzero(expansion_corr > tau_expansion)
                multiplier = np.clip(
                    0.5 + 0.5 * mf_prior_strength * relative_theta3[node],
                    0.5,
                    2.0,
                )
                cap = max(3, min(int(round(0.08 * m * multiplier)), 40, expansion_dictionary.shape[1]))
                ranking = np.argsort(-expansion_corr, kind="stable")
                if indices.size > cap:
                    indices = ranking[:cap]
                for position in indices:
                    selected_triplet_list.append(tuple(int(v) for v in expansion_triplets[position]))
                    selected_corr_list.append(float(expansion_corr[position]))
                expansion_selected = int(len(indices))

        unique_triplets: List[Tuple[int, int, int]] = []
        unique_correlations: List[float] = []
        seen: Set[Tuple[int, int, int]] = set()
        for triplet, score in zip(selected_triplet_list, selected_corr_list):
            if triplet not in seen:
                unique_triplets.append(triplet)
                unique_correlations.append(score)
                seen.add(triplet)

        if not unique_triplets:
            local_supports.append(set())
            local_score_maps.append({})
            local_diagnostics.append({"node": node, "candidate_count": 0, "selected_count": 0})
            continue

        selected_library = np.asarray(unique_triplets, dtype=int)
        expanded_library_union.update(unique_triplets)
        dictionary = np.column_stack([
            X[:, i] * X[:, j] * X[:, k] for i, j, k in selected_library
        ])
        projected_dictionary = dictionary
        projected_residual = residual_i
        if orthogonal_screening:
            projected_dictionary = orthogonal_residualize(low_design, dictionary)
            projected_residual = orthogonal_residualize(low_design, residual_i[:, None]).ravel()
        norms = np.sqrt(np.mean(projected_dictionary ** 2, axis=0))
        valid = norms > 1e-10

        if not np.any(valid):
            local_supports.append(set())
            local_score_maps.append({})
            local_diagnostics.append({
                "node": node,
                "candidate_count": len(unique_triplets),
                "selected_count": 0,
            })
            continue

        local_coef, local_bic = bic_stls_dense(
            projected_dictionary[:, valid],
            projected_residual,
            kappa=effective_local_kappa,
            n_grid=(8 if n >= 80 else 12),
            ridge=1e-8,
            max_iter=(4 if n >= 80 else 5),
        )
        valid_positions = np.flatnonzero(valid)
        selected_positions = valid_positions[local_coef > 1e-10]
        selected_local = selected_library[selected_positions]
        support = {tuple(int(v) for v in triplet) for triplet in selected_local}
        corr_array = np.asarray(unique_correlations)
        score_map = {
            tuple(int(v) for v in triplet): float(score)
            for triplet, score in zip(selected_local, corr_array[selected_positions])
        }
        for triplet in support:
            score_map.setdefault(
                triplet,
                0.0,
            )
        local_supports.append(support)
        local_score_maps.append(score_map)
        local_diagnostics.append({
            "node": node,
            "candidate_count": len(unique_triplets),
            "selected_count": len(support),
            "expansion_soft_count": expansion_selected,
            "residual_source": residual_source,
            "tau_geometry": tau_geometry,
            "mf_relative_theta3": float(relative_theta3[node]),
            **local_bic,
        })
        for triplet in selected_local:
            key = tuple(int(v) for v in triplet)
            local_selection_rows.append({
                "target_node": node,
                "node_i": key[0],
                "node_j": key[1],
                "node_k": key[2],
                "residual_correlation": float(score_map.get(key, 0.0)),
            })

    confirmation_count: Dict[Tuple[int, int, int], int] = {}
    confirmation_scores: Dict[Tuple[int, int, int], List[float]] = {}
    for support, score_map in zip(local_supports, local_score_maps):
        for triplet in support:
            confirmation_count[triplet] = confirmation_count.get(triplet, 0) + 1
            confirmation_scores.setdefault(triplet, []).append(float(score_map.get(triplet, 0.0)))

    accepted: List[Tuple[int, int, int]] = []
    soft_accepted: List[Tuple[int, int, int]] = []
    min_confirmed_fraction = float(np.clip(min_confirmed_triplet_fraction, 0.0, 1.0))
    for triplet, count in confirmation_count.items():
        required = max(1, int(min_end_consistency)) if triplet in geometry_set else max(2, int(min_end_consistency))
        if count >= required:
            accepted.append(triplet)
        elif triplet in geometry_set and count >= 1:
            soft_accepted.append(triplet)
    accepted.sort(
        key=lambda triplet: (
            confirmation_count.get(triplet, 0),
            np.median(confirmation_scores.get(triplet, [0.0])),
        ),
        reverse=True,
    )
    if min_confirmed_fraction > 0.0 and soft_accepted:
        soft_accepted.sort(
            key=lambda triplet: (
                confirmation_count.get(triplet, 0),
                np.median(confirmation_scores.get(triplet, [0.0])),
            ),
            reverse=True,
        )
        soft_cap = max(
            1,
            min(
                len(soft_accepted),
                int(round(min_confirmed_fraction * max(len(accepted), 1))),
            ),
        )
        accepted.extend(soft_accepted[:soft_cap])

    confirmation_rows = [{
        "node_i": triplet[0],
        "node_j": triplet[1],
        "node_k": triplet[2],
        "confirmation_count": confirmation_count[triplet],
        "median_residual_correlation": float(np.median(confirmation_scores.get(triplet, [0.0]))),
        "geometry_candidate": int(triplet in geometry_set),
        "accepted_before_cap": int(triplet in accepted),
    } for triplet in sorted(confirmation_count)]

    global_cap = max(30, min(500, int(max_global_fraction * max(len(selected_edges), 1))))
    accepted_uncapped = len(accepted)
    accepted = accepted[:global_cap]
    accepted_triplets = np.asarray(sorted(accepted), dtype=int) if accepted else np.empty((0, 3), dtype=int)

    protected = n + 1 + len(selected_edges)
    final_sparse, final_target = build_unknown_baseline_joint_design(X, U, selected_edges, accepted_triplets)

    if n >= 80:
        initial_coef, initial_nrmse = solve_sparse_nonnegative_ridge(final_sparse, final_target, JOINT_RIDGE)
        triplet_coef = initial_coef[protected:]
        positive_triplet_coef = triplet_coef[triplet_coef > 1e-10]
        if positive_triplet_coef.size:
            relative_floor = max(
                1e-10,
                float(relative_coefficient_floor) * float(np.median(positive_triplet_coef)),
            )
            gap_mask, gap_diagnostics = largest_gap_select(triplet_coef)
            triplet_mask = gap_mask & (triplet_coef > relative_floor)
            if int(np.sum(triplet_mask)) == 0:
                triplet_mask = triplet_coef > relative_floor
            coefficient_floor = relative_floor
        else:
            triplet_mask = np.zeros_like(triplet_coef, dtype=bool)
            coefficient_floor = math.inf
            gap_diagnostics = {"largest_gap_ratio": 0.0}
        selected_triplets = accepted_triplets[triplet_mask]
        global_selection_diagnostics = {
            "mode": "scalable_sparse_gap",
            "initial_nrmse": float(initial_nrmse),
            "largest_gap_ratio": float(gap_diagnostics.get("largest_gap_ratio", 0.0)),
        }
    else:
        final_coef, global_selection_diagnostics = bic_stls_dense(
            final_sparse.toarray(),
            final_target,
            kappa=global_kappa,
            n_grid=16,
            ridge=1e-8,
            protected=protected,
            max_iter=8,
        )
        triplet_coef = final_coef[protected:]
        positive_triplet_coef = triplet_coef[triplet_coef > 1e-10]
        coefficient_floor = (
            max(1e-10, float(relative_coefficient_floor) * float(np.median(positive_triplet_coef)))
            if positive_triplet_coef.size
            else math.inf
        )
        triplet_mask = triplet_coef > coefficient_floor
        selected_triplets = accepted_triplets[triplet_mask]

    # 支持集采用滞回更新：上一轮已经通过多端确认的结构继续进入
    # 当前联合物理重估，避免 BIC 在相邻轮次把同一结构反复删掉/加回。
    if persisted_triplets:
        selected_triplets = np.asarray(selected_triplets, dtype=int).reshape(-1, 3)

    reduced_sparse, reduced_target = build_unknown_baseline_joint_design(
        X, U, selected_edges, selected_triplets
    )
    final_coef, final_nrmse = solve_sparse_nonnegative_ridge(
        reduced_sparse, reduced_target, JOINT_RIDGE
    )

    diagnostics = {
        "unknown_baseline_mode": True,
        "residual_source": (
            "previous_joint_refit"
            if current_coefficients is not None and current_edges is not None and current_triplets is not None
            else "pair_only_refit"
        ),
        "degree_cv": degree_cv,
        "effective_corr_c": effective_corr_c,
        "orthogonal_screening": orthogonal_screening,
        "projected_candidate_scores": orthogonal_screening and project_candidate_scores,
        "effective_local_kappa": effective_local_kappa,
        "pair_gap": pair_gap,
        "pair_only_nrmse": pair_nrmse,
        "pair_parameter_source": parameter_source,
        "feedback_parameters_used_for_pair_fit": bool(
            parameter_source == "feedback_state_conditioned_pair_fit"
        ),
        "residual_parameter_source": residual_parameter_source,
        "feedback_parameters_used_for_residual": bool(
            residual_parameter_source == "adaptive_feedback_state_for_residual"
        ),
        "feedback_residual_mix_mean": float(
            np.mean(feedback_mix_values) if feedback_mix_values else 0.0
        ),
        "feedback_residual_mix_fraction_positive": float(
            np.mean(np.asarray(feedback_mix_values) > 0.0)
            if feedback_mix_values
            else 0.0
        ),
        "local_nodes": local_diagnostics,
        "local_selection_rows": local_selection_rows,
        "confirmation_rows": confirmation_rows,
        "accepted_triplets_before_global": accepted_triplets,
        "geometry_pool_size": len(geometry_set),
        "expanded_screening_union_size": len(expanded_library_union),
        "accepted_before_cap": accepted_uncapped,
        "accepted_before_global_selection": len(accepted_triplets),
        "selected_after_global_selection": len(selected_triplets),
        "soft_triplets_added": int(min(len(soft_accepted), max(0, len(accepted) - accepted_uncapped))),
        "min_confirmed_triplet_fraction": min_confirmed_fraction,
        "relative_coefficient_floor": float(relative_coefficient_floor),
        "coefficient_floor": float(coefficient_floor),
        "global_selection": global_selection_diagnostics,
    }
    return selected_edges, selected_triplets, final_coef, final_nrmse, diagnostics


def closed_loop_unknown_baseline(
    X: np.ndarray,
    U: np.ndarray,
    edges_pool: np.ndarray,
    triplets_pool: np.ndarray,
    meanfield_scores: Dict,
    corr_c: float = 0.0,
    local_kappa: float = 0.0,
    global_kappa: float = 1.5,
    min_end_consistency: int = 2,
    max_soft_fraction: float = 0.25,
    max_global_fraction: float = 0.50,
    min_confirmed_triplet_fraction: float = 0.0,
    enable_global_residual_expansion: bool = False,
    mf_prior_strength: float = 1.0,
    relative_coefficient_floor: float = 0.10,
    residual_feedback_mix: float = 0.35,
    max_iterations: int = 5,
    parameter_tolerance: float = 1e-3,
    topology_stable_rounds: int = 2,
    feedback_damping: float = 0.5,
    feedback_parameter_enabled: bool = True,
    feedback_pair_fit_enabled: bool = False,
    feedback_pair_prior_strength: float = 0.0,
    feedback_structure_enabled: bool = True,
    final_refit_prior_strength: float = 0.10,
    triplet_vote_threshold: int = 0,
    terminal_refit_enabled: bool = True,
    project_candidate_scores: bool = True,
    orthogonal_screening: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Dict]:
    """平均场引导的闭环高阶重构。

    每一轮包含：
      1. 用当前模型残差进行 ROSR 候选发现；
      2. 在原始稳态方程中统一重估 r0、B、二阶和三阶权重；
      3. 将联合重估得到的节点总作用反馈为下一轮平均场状态；
      4. 检查参数与拓扑是否同时收敛。

    第一轮没有完整联合模型，因此沿用 pair-only 残差；从第二轮开始，
    ROSR 使用上一轮联合模型残差，形成真正的反馈闭环。
    """
    X = np.asarray(X, dtype=float)
    U = np.asarray(U, dtype=float)
    edges_pool = (
        np.asarray(edges_pool, dtype=int).reshape(-1, 2)
        if np.asarray(edges_pool).size
        else np.empty((0, 2), dtype=int)
    )
    triplets_pool = (
        np.asarray(triplets_pool, dtype=int).reshape(-1, 3)
        if np.asarray(triplets_pool).size
        else np.empty((0, 3), dtype=int)
    )
    current_meanfield = dict(meanfield_scores)
    current_edges: Optional[np.ndarray] = None
    current_triplets: Optional[np.ndarray] = None
    current_coefficients: Optional[np.ndarray] = None
    previous_edge_set: Optional[Set[Tuple[int, int]]] = None
    previous_triplet_set: Optional[Set[Tuple[int, int, int]]] = None
    triplet_support_history: List[Set[Tuple[int, int, int]]] = []
    feedback_history: List[Dict] = []
    stable_rounds = 0
    history: List[Dict] = []
    final_result: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, Dict]] = None

    iteration_limit = max(int(max_iterations), 1)
    required_stable_rounds = max(int(topology_stable_rounds), 1)
    for iteration in range(iteration_limit):
        selected_edges, selected_triplets, coefficients, weighted_nrmse, rosr_diag = (
            unified_rosr_unknown_baseline(
                X=X,
                U=U,
                edges=edges_pool,
                triplets_pool=triplets_pool,
                meanfield_scores=current_meanfield,
                corr_c=corr_c,
                project_candidate_scores=project_candidate_scores,
                orthogonal_screening=orthogonal_screening,
                local_kappa=local_kappa,
                global_kappa=global_kappa,
                min_end_consistency=min_end_consistency,
                max_soft_fraction=max_soft_fraction,
                max_global_fraction=max_global_fraction,
                min_confirmed_triplet_fraction=min_confirmed_triplet_fraction,
                enable_global_residual_expansion=enable_global_residual_expansion,
                mf_prior_strength=mf_prior_strength,
                relative_coefficient_floor=relative_coefficient_floor,
                residual_feedback_mix=residual_feedback_mix,
                current_edges=current_edges if feedback_structure_enabled else None,
                current_triplets=current_triplets if feedback_structure_enabled else None,
                current_coefficients=current_coefficients if feedback_structure_enabled else None,
                use_feedback_parameters_for_pair_fit=bool(
                    feedback_parameter_enabled
                    and feedback_pair_fit_enabled
                    and iteration > 0
                ),
                feedback_pair_prior_strength=(
                    float(feedback_pair_prior_strength)
                    if feedback_parameter_enabled and iteration > 0
                    else 0.0
                ),
                use_feedback_parameters_for_residual=bool(
                    feedback_parameter_enabled and iteration > 0
                ),
            )
        )

        if feedback_parameter_enabled:
            updated_meanfield = meanfield_feedback_from_joint(
                current_meanfield,
                coefficients,
                X.shape[1],
                selected_edges,
                selected_triplets,
                damping=feedback_damping,
            )
        else:
            updated_meanfield = current_meanfield
        parameter_delta = _relative_parameter_delta(current_meanfield, updated_meanfield)
        edge_set = {tuple(int(v) for v in edge) for edge in selected_edges.tolist()}
        triplet_set = {
            tuple(int(v) for v in triplet) for triplet in selected_triplets.tolist()
        }
        triplet_support_history.append(triplet_set)
        topology_unchanged = (
            previous_edge_set is not None
            and previous_triplet_set is not None
            and edge_set == previous_edge_set
            and triplet_set == previous_triplet_set
        )
        stable_rounds = stable_rounds + 1 if topology_unchanged else 0
        converged = (
            parameter_delta <= float(parameter_tolerance)
            and stable_rounds >= required_stable_rounds
        )
        history.append({
            "iteration": iteration + 1,
            "residual_source": rosr_diag.get("residual_source", "pair_only_refit"),
            "selected_pair_count": int(len(selected_edges)),
            "selected_triplet_count": int(len(selected_triplets)),
            "weighted_nrmse": float(weighted_nrmse),
            "parameter_delta": float(parameter_delta),
            "topology_unchanged": int(topology_unchanged),
            "stable_rounds": int(stable_rounds),
            "converged": int(converged),
            "B_before_feedback": float(current_meanfield.get("B_hat", 0.0)),
            "B_after_feedback": float(updated_meanfield["B_hat"]),
            "r0_change_l2": float(
                np.linalg.norm(
                    np.asarray(updated_meanfield["r0_hat"])
                    - np.asarray(current_meanfield.get("r0_hat", np.zeros(X.shape[1])))
                )
            ),
            "theta2_change_l2": float(
                np.linalg.norm(
                    np.asarray(updated_meanfield["theta2"])
                    - np.asarray(current_meanfield.get("theta2", np.zeros(X.shape[1])))
                )
            ),
            "theta3_change_l2": float(
                np.linalg.norm(
                    np.asarray(updated_meanfield["theta3"])
                    - np.asarray(current_meanfield.get("theta3", np.zeros(X.shape[1])))
                )
            ),
        })
        feedback_history.append({
            "iteration": iteration + 1,
            "B_hat": float(updated_meanfield.get("B_hat", np.nan)),
            "r0_hat": np.asarray(
                updated_meanfield.get("r0_hat", np.full(X.shape[1], np.nan)),
                dtype=float,
            ).copy(),
        })
        rosr_diag["closed_loop_iteration"] = iteration + 1
        rosr_diag["closed_loop_parameter_delta"] = parameter_delta
        rosr_diag["closed_loop_converged"] = converged
        final_result = (
            selected_edges,
            selected_triplets,
            coefficients,
            weighted_nrmse,
            rosr_diag,
        )
        current_meanfield = updated_meanfield
        if feedback_structure_enabled:
            current_edges = selected_edges
            current_triplets = selected_triplets
            current_coefficients = coefficients
        previous_edge_set = edge_set
        previous_triplet_set = triplet_set
        if converged:
            break

    if final_result is None:
        raise RuntimeError("闭环重构未执行任何迭代。")
    selected_edges, selected_triplets, coefficients, weighted_nrmse, diagnostics = final_result
    diagnostics = dict(diagnostics)
    last_edges = np.asarray(selected_edges, dtype=int).reshape(-1, 2)
    last_triplets = np.asarray(selected_triplets, dtype=int).reshape(-1, 3)
    last_coefficients = np.asarray(coefficients, dtype=float).copy()
    final_meanfield = dict(current_meanfield)
    effective_vote_threshold = int(triplet_vote_threshold)
    if effective_vote_threshold <= 0:
        # Heterogeneous degree distributions make local supports less stable:
        # retain one-round discoveries and let the terminal joint fit arbitrate.
        pool_degree = np.bincount(edges_pool.reshape(-1), minlength=X.shape[1]).astype(float)
        pool_degree_mean = float(np.mean(pool_degree)) if pool_degree.size else 0.0
        pool_degree_cv = (
            float(np.std(pool_degree) / pool_degree_mean)
            if pool_degree_mean > 0.0 else 0.0
        )
        effective_vote_threshold = 1 if pool_degree_cv >= 0.55 else max(2, required_stable_rounds)

    if triplet_support_history:
        support_count: Dict[Tuple[int, int, int], int] = {}
        for support in triplet_support_history:
            for triplet in support:
                support_count[triplet] = support_count.get(triplet, 0) + 1
        consensus_threshold = max(1, effective_vote_threshold)
        consensus_triplets = {
            triplet for triplet, count in support_count.items()
            if count >= consensus_threshold
        }
        if consensus_triplets:
            consensus_triplets_array = np.asarray(sorted(consensus_triplets), dtype=int)
            selected_triplets = consensus_triplets_array
            diagnostics["closed_loop_triplet_consensus_threshold"] = int(consensus_threshold)
            diagnostics["closed_loop_triplet_consensus_size"] = int(len(consensus_triplets))
            diagnostics["closed_loop_triplet_union_size"] = int(len(support_count))

    # Keep the last iterative estimate for mechanism-level diagnostics.  The
    # arrays are consumed by the probe code and removed before JSON output.
    terminal_support_edges = np.asarray(selected_edges, dtype=int).copy()
    terminal_support_triplets = np.asarray(selected_triplets, dtype=int).copy()
    diagnostics["_terminal_support_edges"] = terminal_support_edges
    diagnostics["_terminal_support_triplets"] = terminal_support_triplets
    diagnostics["_preterminal_last_edges"] = last_edges
    diagnostics["_preterminal_last_triplets"] = last_triplets
    diagnostics["_preterminal_last_coefficients"] = last_coefficients

    if terminal_refit_enabled:
        # The final loop iteration updates the mean-field state after its joint
        # fit. Explicitly refit the final support once more so that this last
        # feedback update participates in the returned unified estimate.
        coefficients, weighted_nrmse, terminal_diag = unified_joint_refit_unknown_baseline(
            X=X,
            U=U,
            edges=selected_edges,
            triplets=selected_triplets,
            feedback_meanfield=final_meanfield if feedback_parameter_enabled else None,
            reference_edges=last_edges,
            reference_triplets=last_triplets,
            reference_coefficients=last_coefficients,
            prior_strength=final_refit_prior_strength if feedback_parameter_enabled else 0.0,
        )
        diagnostics.update(terminal_diag)
    else:
        # A genuine terminal-refit ablation returns the last iterative fit.
        # Keep its support and coefficients paired; do not substitute the
        # consensus support, which would require another joint refit.
        selected_edges = last_edges
        selected_triplets = last_triplets
        coefficients = last_coefficients
        terminal_design, terminal_target = build_unknown_baseline_joint_design(
            X, U, selected_edges, selected_triplets
        )
        terminal_residual = terminal_target - terminal_design @ coefficients
        weighted_nrmse = float(
            np.linalg.norm(terminal_residual)
            / max(np.linalg.norm(terminal_target), 1e-15)
        )
        diagnostics.update({
            "terminal_unified_refit": False,
            "terminal_refit_prior_strength": 0.0,
            "terminal_refit_support_edges": int(len(selected_edges)),
            "terminal_refit_support_triplets": int(len(selected_triplets)),
            "terminal_refit_parameter_prior_used": False,
        })
    diagnostics.update({
        "closed_loop_enabled": True,
        "closed_loop_iterations": len(history),
        "closed_loop_converged": bool(history[-1]["converged"]),
        "closed_loop_parameter_tolerance": float(parameter_tolerance),
        "closed_loop_topology_stable_rounds_required": required_stable_rounds,
        "closed_loop_feedback_damping": float(feedback_damping),
        "closed_loop_residual_feedback_mix": float(residual_feedback_mix),
        "closed_loop_parameter_feedback_enabled": bool(feedback_parameter_enabled),
        "closed_loop_pair_feedback_enabled": bool(
            feedback_parameter_enabled and feedback_pair_fit_enabled
        ),
        "closed_loop_pair_prior_strength": float(
            feedback_pair_prior_strength
            if feedback_parameter_enabled
            else 0.0
        ),
        "closed_loop_structure_feedback_enabled": bool(feedback_structure_enabled),
        "closed_loop_final_refit_after_feedback": bool(terminal_refit_enabled),
        "closed_loop_triplet_vote_threshold": int(effective_vote_threshold),
        "closed_loop_history": history,
        "feedback_meanfield": final_meanfield,
        "_iteration_supports": [
            np.asarray(sorted(support), dtype=int).reshape(-1, 3)
            if support
            else np.empty((0, 3), dtype=int)
            for support in triplet_support_history
        ],
        "_feedback_history": feedback_history,
    })
    return selected_edges, selected_triplets, coefficients, weighted_nrmse, diagnostics
