"""Single source of the manuscript input and inference settings."""
from ..config import ExperimentConfig
from ..steady_state import generate_unknown_baseline_data as independent_data

def configuration(n=50, m=300, noise=0.01, coverage=0.70):
    return ExperimentConfig(
        n=n, m=m, mean_degree=10.0, ws_rewire_prob=0.1, e3_edge_ratio=0.2,
        rho3=0.5, free_triplet_fraction=0, noise=noise, u_noise=0, perturbation_fraction=coverage,
        perturbation_scale=0.7, r0_spread=0.15, data_mode="random_u_steady", pair_mode="auto",
        rosr_corr_c=0.35, rosr_local_kappa=0, rosr_min_ends=2, rosr_max_soft_fraction=0.15,
        rosr_max_global_fraction=0.50, rosr_min_confirmed_triplet_fraction=0,
        enable_global_residual_expansion=False, mf_prior_strength=1.0, closed_loop_enabled=True,
        closed_loop_max_iterations=3, closed_loop_parameter_tolerance=1e-3,
        closed_loop_topology_stable_rounds=2, closed_loop_feedback_damping=0.50,
        closed_loop_residual_feedback_mix=0.35, closed_loop_final_refit_prior_strength=0.10,
        closed_loop_triplet_vote_threshold=0,
    )

BASELINES = {"NNLS":"HO-NNLS-Balanced", "Signal Lasso":"HO-Signal-Lasso-Balanced", "SINDy":"Full-Joint-HO-SINDy-Balanced"}
