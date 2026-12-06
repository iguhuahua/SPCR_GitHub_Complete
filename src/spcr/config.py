from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class PhysicalConfig:
    B_true: float = 1.0
    sigma2_true: float = 0.05
    sigma3_true: float = 0.02


@dataclass
class ExperimentConfig:
    # Data and topology
    n: int = 50
    m: int = 300
    topology: str = "ALL"
    topology_data_dir: str = ""
    mean_degree: float = 10.0
    ws_rewire_prob: float = 0.10
    e3_edge_ratio: float = 0.20
    rho3: float = 0.50
    free_triplet_fraction: float = 0.0
    noise: float = 0.0
    u_noise: float = 0.0
    data_mode: str = "random_u_steady"
    perturbation_fraction: float = 0.70
    perturbation_scale: float = 0.70
    r0_spread: float = 0.15

    # Randomness
    seed_mode: str = "random"
    master_seed: int = 20260723
    seed_start: int = 2026
    seed_count: int = 10
    seed_list: str = ""

    # Steady-state solver and checks
    steady_solver: str = "fixed_point"
    steady_tolerance: float = 5e-8
    fp_damping: float = 0.10
    fp_tolerance: float = 1e-10
    fp_max_iter: int = 5000
    ode_t_end: float = 100.0
    ode_rtol: float = 1e-3
    ode_atol: float = 1e-5

    # Mean field
    mf_robust_iterations: int = 4
    mf_huber_delta: float = 1.5
    mf_ridge: float = 1e-8
    mf_positive_threshold: float = 1e-8
    mf_min_valid_fraction: float = 0.20

    # Pair stage
    b_grid_half_width: float = 0.15
    b_grid_step: float = 0.03
    pair_local_kappa: float = 1.50
    pair_mode: str = "auto"

    # ROSR
    rosr_relative_coef_floor: float = 0.10
    rosr_corr_c: float = 0.0
    rosr_project_candidate_scores: bool = True
    rosr_orthogonal_screening: bool = True
    rosr_local_kappa: float = 0.0
    rosr_global_kappa: float = 1.50
    rosr_min_ends: int = 2
    rosr_max_soft_fraction: float = 0.10
    rosr_max_global_fraction: float = 0.50
    rosr_min_confirmed_triplet_fraction: float = 0.0
    enable_global_residual_expansion: bool = False
    mf_prior_strength: float = 1.0

    # Closed-loop feedback
    closed_loop_enabled: bool = False
    closed_loop_max_iterations: int = 3
    closed_loop_parameter_tolerance: float = 1e-3
    closed_loop_topology_stable_rounds: int = 2
    closed_loop_feedback_damping: float = 0.5
    closed_loop_residual_feedback_mix: float = 0.35
    closed_loop_final_refit_prior_strength: float = 0.10
    closed_loop_triplet_vote_threshold: int = 0

    # Diagnostics and output
    diagnostic_sample_rows: int = 4000
    diagnostic_feature_limit: int = 200
    output: str = "results"
    resume: bool = False
    quick: bool = False

    def apply_n100_preset(self) -> None:
        """N=100 preset only adjusts scale-related parameters, not M."""
        self.n = 100
        self.mean_degree = 10.0
        self.rosr_corr_c = 0.50
        self.rosr_local_kappa = 0.70
        self.rosr_min_ends = 2
        self.rosr_max_soft_fraction = 0.15
        self.b_grid_step = 0.03
        self.pair_local_kappa = 1.50
        self.closed_loop_feedback_damping = 0.5
        self.closed_loop_residual_feedback_mix = 0.35

    def apply_quick_preset(self) -> None:
        self.n = min(self.n, 20)
        self.m = min(self.m, 80)
        self.seed_count = min(self.seed_count, 1)

    def validate(self) -> None:
        if self.n < 3:
            raise ValueError("n must be at least 3.")
        if self.m < 2:
            raise ValueError("m must be at least 2.")
        if not 0.0 < self.mean_degree < self.n:
            raise ValueError("mean_degree must be in (0, n).")
        if not 0.0 <= self.ws_rewire_prob <= 1.0:
            raise ValueError("ws_rewire_prob must be in [0, 1].")
        if not 0.0 < self.e3_edge_ratio <= 2.0:
            raise ValueError("e3_edge_ratio must be in (0, 2].")
        if not 0.0 <= self.rho3 <= 1.0:
            raise ValueError("rho3 must be in [0, 1].")
        if not 0.0 <= self.free_triplet_fraction <= 1.0:
            raise ValueError("free_triplet_fraction must be in [0, 1].")
        if self.noise < 0.0 or self.u_noise < 0.0:
            raise ValueError("noise and u_noise must be non-negative.")
        if not 0.0 <= self.perturbation_fraction <= 1.0:
            raise ValueError("perturbation_fraction must be in [0, 1].")
        if self.perturbation_scale <= 0.0:
            raise ValueError("perturbation_scale must be positive.")
        if self.r0_spread < 0.0 or self.r0_spread >= 1.0:
            raise ValueError("r0_spread must be in [0, 1).")
        if self.steady_tolerance <= 0.0:
            raise ValueError("steady_tolerance must be positive.")
        if self.pair_mode not in ("auto", "gmm", "bic"):
            raise ValueError("pair_mode must be auto, gmm or bic.")
        if self.rosr_min_ends not in (1, 2, 3):
            raise ValueError("rosr_min_ends must be 1, 2 or 3.")
        if self.closed_loop_max_iterations < 1:
            raise ValueError("closed_loop_max_iterations must be at least 1.")
        if self.closed_loop_parameter_tolerance <= 0.0:
            raise ValueError("closed_loop_parameter_tolerance must be positive.")
        if self.closed_loop_topology_stable_rounds < 1:
            raise ValueError("closed_loop_topology_stable_rounds must be at least 1.")
        if not 0.0 < self.closed_loop_feedback_damping <= 1.0:
            raise ValueError("closed_loop_feedback_damping must be in (0, 1].")
        if not 0.0 <= self.closed_loop_residual_feedback_mix <= 1.0:
            raise ValueError("closed_loop_residual_feedback_mix must be in [0, 1].")
        if self.closed_loop_final_refit_prior_strength < 0.0:
            raise ValueError("closed_loop_final_refit_prior_strength must be non-negative.")
        if self.closed_loop_triplet_vote_threshold < 0:
            raise ValueError("closed_loop_triplet_vote_threshold must be non-negative.")
        if self.topology.upper() not in (
            "ALL", "ER", "BA", "WS", "KARATE", "DOLPHINS", "DBLP", "HOSPITAL_3", "HIGH_SCHOOL_3"
        ):
            raise ValueError(
                "topology must be ALL, ER, BA, WS, KARATE, DOLPHINS, DBLP, HOSPITAL_3 or HIGH_SCHOOL_3."
            )
        if self.data_mode != "random_u_steady":
            raise ValueError("unsupported data_mode.")
        if self.steady_solver not in ("fixed_point", "ode"):
            raise ValueError("steady_solver must be fixed_point or ode.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def output_path(self) -> Path:
        return Path(self.output).expanduser().resolve()
