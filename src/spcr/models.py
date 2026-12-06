from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Tuple

import numpy as np

Triplet = FrozenSet[int]
Edge = Tuple[int, int]


@dataclass
class PairStage:
    B_grid: np.ndarray
    score_matrix: np.ndarray
    median_scores: np.ndarray
    posterior_high: np.ndarray
    component_means: np.ndarray
    component_weights: np.ndarray
    A2_core: np.ndarray
    A2_broad: np.ndarray
    B_core: float
    B_broad: float
    B_selected: float
    sigma2_selected: float


@dataclass
class TrialSummary:
    topology: str
    seed: int
    N: int
    M: int
    mean_degree: float
    rho3: float
    noise: float
    u_noise: float
    data_mode: str
    perturbation_fraction: float
    perturbation_scale: float

    B_true: float
    B_mf: float
    B_hat: float
    r0_mae_mf: float
    r0_rmse_mf: float
    r0_corr_mf: float
    r0_mae_final: float
    r0_rmse_final: float
    r0_corr_final: float
    mf_nrmse: float
    mf_condition: float
    mf_min_valid_count: int

    sigma2_true: float
    sigma2_hat: float
    sigma3_true: float
    sigma3_hat: float

    E2_true: int
    E2_pool: int
    E2_hat: int
    precision_2: float
    recall_2: float
    f1_2: float

    E3_true: int
    E3_pool: int
    E3_hat: int
    precision_3: float
    recall_3: float
    f1_3: float

    weighted_nrmse: float
    pair_gap_ratio: float
    max_fixed_point_residual: float
    joint_rank_estimate: int
    joint_condition_estimate: float
    max_pair_triplet_correlation: float
    closed_loop_enabled: bool
    closed_loop_iterations: int
    closed_loop_converged: bool
    closed_loop_final_parameter_delta: float
    elapsed_seconds: float
    run_directory: str
