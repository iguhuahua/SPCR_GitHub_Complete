"""Reproduce TNSE Fig. 3(c) and Figs. 4-6 under the manuscript protocol.

The original independent-input main benchmark is reused only at the identical
N=50, M=300, noise=.01, coverage=.70 setting. No fitted results are interpolated.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, json, hashlib, time, platform
import numpy as np
from .protocol import independent_data, configuration, BASELINES
from spcr import paper_suite
from spcr.config import PhysicalConfig

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'runs/extended'
RUN_SCHEMA="tnse_independent_all_settings_20261204_v1"
TOPOLOGIES=('ER','BA','WS')
METRICS=('f1_3','precision_3','recall_3','TP_3','FP_3','FN_3','E3_hat',
         'f1_2','precision_2','recall_2','r0_rmse','B_abs_error',
         'sigma2_abs_error','sigma3_abs_error','elapsed_seconds')

def cases():
    # Common settings are saved once and reused across the three sweeps.
    specs={}
    for seed in range(2026,2036):
        for top in TOPOLOGIES:
            for db in (30,35,40,45,50,55,60):
                key=f'{top}_{seed}_M300_cov070_noise{db}dB'
                specs[key]=dict(kind='sweep',topology=top,seed=seed,m=300,coverage=.70,noise=10**(-db/20))
            for m in range(200,501,50):
                key=f'{top}_{seed}_M{m}_cov070_noise40dB'
                specs[key]=dict(kind='sweep',topology=top,seed=seed,m=m,coverage=.70,noise=.01)
            for pct in range(30,91,10):
                key=f'{top}_{seed}_M300_cov{pct:03}_noise40dB'
                specs[key]=dict(kind='sweep',topology=top,seed=seed,m=300,coverage=pct/100,noise=.01)
            specs[f'calibration_{top}_{seed}']=dict(kind='calibration',topology=top,seed=seed,m=300,coverage=.70,noise=.01)
        for top,n in (('ER',100),('BA',100),('WS',100),('HIGH_SCHOOL_3',100),('KARATE',34)):
            specs[f'cross_{top}_{seed}']=dict(kind='cross',topology=top,seed=seed,n=n,m=600,coverage=.70,noise=.01)
    return specs

def run_one(key,spec,output_dir,source_fingerprint):
    path=Path(output_dir)/f'{key}.json'
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        if previous.get('run_schema')!=RUN_SCHEMA or previous.get('source_fingerprint')!=source_fingerprint:
            raise RuntimeError(f'Incompatible cached record: {path.name}')
        if previous.get('case')!=spec:
            raise RuntimeError(f'Cached configuration mismatch: {path.name}')
        return key,'cached'
    start=time.perf_counter()
    cfg=configuration(n=spec.get('n',50),m=spec['m'],noise=spec['noise'],coverage=spec['coverage'])
    cfg.topology_data_dir=str(ROOT/'data/semi_real')
    # Cross-topology runs retain the main inference settings, including the
    # two-endpoint rule and relative coefficient floor. Only N, M, and topology
    # change. Empirical topology loaders determine their own observed supports.
    if spec['kind']=='calibration':
        cfg.closed_loop_max_iterations=8
    paper_suite.generate_unknown_baseline_data=independent_data
    physical=PhysicalConfig()
    trial=paper_suite._prepare_trial(cfg,physical,spec['topology'],spec['seed'],train_fraction=1.)
    data=trial['data']
    # Reconstruct the applied inputs with changed baselines but the same random
    # stream: the design cannot access baseline values when constructing U.
    assert float(np.min(data['U']))>=-.65
    assert float(np.max(data['sample_residuals']))<=cfg.steady_tolerance
    assert cfg.rosr_min_ends==2 and cfg.rosr_relative_coef_floor==0.10
    result=paper_suite.run_method('Closed-loop',trial,cfg,physical)
    outputs={'SPCR':result}
    if spec['kind']=='cross':
        for label,method in BASELINES.items():
            outputs[label]=paper_suite.run_method(method,trial,cfg,physical)
    rows={}
    for label,result in outputs.items():
        row={k:float(result[k]) for k in METRICS if k in result}
        row['selected_edges']=np.asarray(result['_edges'],dtype=int).tolist()
        row['selected_triples']=np.asarray(result['_triplets'],dtype=int).tolist()
        row['coefficients']=np.asarray(result['_coefficients'],dtype=float).tolist()
        rows[label]=row
    record={'run_schema':RUN_SCHEMA,'source_fingerprint':source_fingerprint,
            'case':spec,'configuration':asdict(cfg),'input_protocol':'independent_of_realized_baselines_common_floor',
            'input_sha256':hashlib.sha256(data['U'].tobytes()).hexdigest(),
            'maximum_equilibrium_residual':float(np.max(data['sample_residuals'])),
            'nodes':cfg.n,'true_edges':len(trial['true_edges']),'true_triples':len(trial['triplets_true_set']),
            'true_edge_support':np.asarray(sorted(tuple(sorted(edge)) for edge in trial['true_edges']),dtype=int).tolist(),
            'true_triple_support':np.asarray(sorted(tuple(sorted(triple)) for triple in trial['triplets_true_set']),dtype=int).tolist(),
            'methods':rows,'history':outputs['SPCR'].get('closed_loop_history',[]),
            'elapsed_total':time.perf_counter()-start}
    from ..cli import atomic_json
    atomic_json(path,record)
    return key,round(record['elapsed_total'],1)

