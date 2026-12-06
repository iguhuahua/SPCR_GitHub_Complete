"""Inference without access to ground-truth parameters or supports."""
import numpy as np
from .experiments.protocol import configuration
from .meanfield import simple_high_order_meanfield_unknown_baseline
from .pair_stage import infer_pair_stage, candidate_edges, candidate_triplets
from .rosr import closed_loop_unknown_baseline


def reconstruct(X, U, config=None):
    """Return pair/triple supports, physical coefficients, and diagnostics.

    X and U have shape (observations, nodes). Coefficient order is node
    baselines, B, pair coefficients, then triple coefficients. Default settings
    are the paper's three-update protocol. This is a capped estimator, not a
    promise that the support/parameter stopping test has been met.
    """
    X=np.asarray(X,dtype=float); U=np.asarray(U,dtype=float)
    if X.ndim!=2 or U.shape!=X.shape or min(X.shape)<2 or X.shape[1]<3:
        raise ValueError('X and U must have the same (M,N) shape, M>=2 and N>=3.')
    if not np.isfinite(X).all() or not np.isfinite(U).all() or np.any(X<0):
        raise ValueError('States must be nonnegative; X and U must be finite.')
    cfg=configuration(n=X.shape[1],m=X.shape[0]) if config is None else config
    if (cfg.m,cfg.n)!=X.shape:
        raise ValueError('Configuration dimensions do not match X and U.')
    mf=simple_high_order_meanfield_unknown_baseline(X,U,cfg)
    pair=infer_pair_stage(X,U,mf,cfg.n,cfg.b_grid_half_width,cfg.b_grid_step,
                          cfg.pair_local_kappa,cfg.pair_mode)
    edges,trips,coef,_,diag=closed_loop_unknown_baseline(
        X=X,U=U,edges_pool=candidate_edges(pair.A2_broad),
        triplets_pool=candidate_triplets(pair.A2_broad),meanfield_scores=mf,
        corr_c=cfg.rosr_corr_c,project_candidate_scores=cfg.rosr_project_candidate_scores,
        orthogonal_screening=cfg.rosr_orthogonal_screening,local_kappa=cfg.rosr_local_kappa,
        global_kappa=cfg.rosr_global_kappa,min_end_consistency=cfg.rosr_min_ends,
        max_soft_fraction=cfg.rosr_max_soft_fraction,max_global_fraction=cfg.rosr_max_global_fraction,
        min_confirmed_triplet_fraction=cfg.rosr_min_confirmed_triplet_fraction,
        enable_global_residual_expansion=cfg.enable_global_residual_expansion,
        mf_prior_strength=cfg.mf_prior_strength,relative_coefficient_floor=cfg.rosr_relative_coef_floor,
        max_iterations=cfg.closed_loop_max_iterations,parameter_tolerance=cfg.closed_loop_parameter_tolerance,
        topology_stable_rounds=cfg.closed_loop_topology_stable_rounds,
        feedback_damping=cfg.closed_loop_feedback_damping,
        residual_feedback_mix=cfg.closed_loop_residual_feedback_mix,
        final_refit_prior_strength=cfg.closed_loop_final_refit_prior_strength,
        triplet_vote_threshold=cfg.closed_loop_triplet_vote_threshold)
    return {'edges':edges,'triples':trips,'coefficients':coef,
            'meanfield':mf,'diagnostics':diag}
