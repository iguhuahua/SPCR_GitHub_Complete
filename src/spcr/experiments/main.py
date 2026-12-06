"""Reproduce the independent-input SPCR benchmark and matched ablations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from spcr import paper_suite, rosr
from spcr.config import ExperimentConfig, PhysicalConfig
from spcr.steady_state import simulate_states
from spcr.paper_suite import candidate_triplets
from itertools import combinations

TOPOLOGIES = ("ER", "BA", "WS")






def weight_error(coef, edges, triples, trial, physical, order):
    n = len(trial["data"]["r0_true"])
    if order == 2:
        support, values, truth, scale = edges, coef[n+1:n+1+len(edges)], trial["true_edges"], physical.sigma2_true
    else:
        support, values, scale = triples, coef[n+1+len(edges):], physical.sigma3_true
        truth = {tuple(sorted(e)) for e in trial["triplets_true_set"]}
    assert len(support) == len(values)
    estimated = {tuple(sorted(e)): float(w) for e, w in zip(support, values)}
    error = sum((estimated.get(e, 0) - (scale if e in truth else 0))**2 for e in estimated.keys() | truth)
    return (error / (len(truth) * scale**2))**0.5


def record(name, output, trial, physical):
    coef, edges, triples = (output[key] for key in ("_coefficients", "_edges", "_triplets"))
    truth = trial["data"]["r0_true"]
    return {"method": name, **{key: output[key] for key in (
        "f1_3", "recall_3", "precision_3", "TP_3", "FP_3", "FN_3", "E3_hat", "elapsed_seconds")},
        "baseline_error": float(np.linalg.norm(coef[:len(truth)] - truth) / np.linalg.norm(truth)),
        "B_error": abs(float(coef[len(truth)]) - physical.B_true) / physical.B_true,
        "w2_error": weight_error(coef, edges, triples, trial, physical, 2),
        "w3_error": weight_error(coef, edges, triples, trial, physical, 3)}




def fixed_support(trial, main, physical):
    edges, triples = main["_edges"], main["_triplets"]
    design, target = rosr.build_unknown_baseline_joint_design(trial["X_train"], trial["U_train"], edges, triples)
    held = trial["meanfield"]["r0_hat"]
    n = len(held)
    conditional_target = target - design[:, :n] @ held

    def positive_part(matrix, response):
        return rosr.solve_sparse_nonnegative_ridge(matrix, response)[0]

    records = []
    for name, solve in (("positive_part", positive_part),):
        for variable, coef in (("joint", solve(design, target)),
                               ("fixed", np.concatenate((held, solve(design[:, n:], conditional_target))))):
            records.append({"solver": name, "baselines": variable,
                            "w3_error": weight_error(coef, edges, triples, trial, physical, 3)})
    return records


def run_case(topology, seed):
    paper_suite.generate_unknown_baseline_data = independent_data
    config = configuration()
    physical = PhysicalConfig()
    trial = paper_suite._prepare_trial(config, physical, topology, seed, train_fraction=1)
    run = paper_suite.run_method
    main = run("Closed-loop", trial, config, physical)
    methods = [record("SPCR", main, trial, physical)]
    for name, implementation in BASELINES.items():
        methods.append(record(name, run(implementation, trial, config, physical), trial, physical))
    results = fixed_support(trial, main, physical)

    variants = (
        ("No structure feedback", "Closed-loop", trial, config, {"feedback_structure_enabled": False}),
    )
    modules = [record(label, run(name, data, cfg, physical, **switches), trial, physical)
               for label, name, data, cfg, switches in variants]

    generating = {tuple(sorted(edge)) for edge in trial["triplets_true_set"]}
    generating_closed = {e for e in generating if all(p in trial["true_edges"] for p in combinations(e, 2))}
    generating_open = generating - generating_closed
    selected = {tuple(edge) for edge in main["_triplets"]}
    audit = {
        "edges": len(trial["true_edges"]), "triples": len(generating),
        "pool_size": len(trial["triplets_pool"]), "closed_true": len(generating_closed),
        "open_true": len(generating_open), "closed_recovered": len(generating_closed & selected),
        "open_recovered": len(generating_open & selected),
        "input_lower_bound": int((trial["U_train"] == -0.65).sum()),
        "observed_zero": int((trial["X_train"] == 0).sum()),
        "maximum_equilibrium_residual": float(np.max(trial["data"]["sample_residuals"])),
        "initial_baseline_error": float(np.linalg.norm(trial["meanfield"]["r0_hat"] - trial["data"]["r0_true"])
                                       / np.linalg.norm(trial["data"]["r0_true"])),
    }
    states = trial["X_train"]
    average = states.mean(axis=1)
    design_conditions = []
    for column in states.T:
        selected_rows = column > config.mf_positive_threshold
        design = np.column_stack((-np.ones(len(column)), column, average, average**2))[selected_rows]
        design_conditions.append(float(np.linalg.cond(design / np.sqrt((design**2).mean(axis=0)))))
    audit["median_condition"] = float(np.median(design_conditions))
    audit["B_profile"] = trial["meanfield"]["B_profile_coarse_sse"].tolist()
    return {"topology": topology, "seed": seed, "methods": methods, "refits": results, "modules": modules,
            "audit": audit}





from .protocol import independent_data, configuration, BASELINES
