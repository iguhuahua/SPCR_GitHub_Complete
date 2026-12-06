"""Paired independent-input experiments, fixed before inspecting results.

Run with: python -m spcr run candidate-weight
Original inference implementation is snapshotted unchanged under spcr.
"""
from __future__ import annotations
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import argparse,copy,functools,hashlib,itertools,json,platform,time,traceback
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import scipy
from spcr import paper_suite,steady_state,rosr
from spcr.config import PhysicalConfig
from .protocol import configuration,independent_data,BASELINES

ROOT=Path(__file__).resolve().parents[3]
RESULTS=ROOT/'results';DATA=ROOT/'observations'
TOPS=['ER','BA','WS'];SEEDS=list(range(2026,2036));LOG_SD=.5
METHODS={'SPCR':'Closed-loop',**BASELINES}

def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x

def atomic_json(path,obj):
    from ..cli import atomic_json as write_json
    write_json(path,jsonable(obj))

def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def weighted_pressure(X,triples,weights):
    result=np.zeros_like(X,dtype=float)
    for (i,j,k),weight in zip(triples,weights):
        result[:,i]+=weight*X[:,j]*X[:,k]
        result[:,j]+=weight*X[:,i]*X[:,k]
        result[:,k]+=weight*X[:,i]*X[:,j]
    return result

def forward_solve(adjacency,triples,w2,w3,R,X0,cfg,physical):
    weighted_adj=np.zeros_like(adjacency,dtype=float)
    ii,jj=np.where(np.triu(adjacency,1)>0)
    weighted_adj[ii,jj]=w2;weighted_adj[jj,ii]=w2
    X=X0.copy()
    for iteration in range(1,cfg.fp_max_iter+1):
        pressure=X@weighted_adj.T+weighted_pressure(X,triples,w3)
        raw=np.maximum((R-pressure)/physical.B_true,0)
        nxt=(1-cfg.fp_damping)*X+cfg.fp_damping*raw
        delta=float(np.max(np.abs(nxt-X)));scale=1+float(np.max(np.abs(X)))
        X=nxt
        if delta<=cfg.fp_tolerance*scale:break
    else:raise RuntimeError('Weighted fixed-point solve did not converge')
    residual=X*(R-physical.B_true*X-X@weighted_adj.T-weighted_pressure(X,triples,w3))
    per_sample=np.max(np.abs(residual),axis=1)
    assert np.max(per_sample)<=cfg.steady_tolerance
    return X,iteration,per_sample

def generate_data(adjacency,triples,config,physical,rng_state,rng_noise,*,regime,seed,topology):
    n=adjacency.shape[0];shape=(config.m,n)
    ii,jj=np.where(np.triu(adjacency,1)>0)
    if regime=='homogeneous':
        data=independent_data(adjacency,triples,config,physical,rng_state,rng_noise)
        w2=np.full(len(ii),physical.sigma2_true);w3=np.full(len(triples),physical.sigma3_true)
    else:
        # Independent weight stream: no change to topology, baseline, input or
        # standardized state-noise draws when magnitude heterogeneity changes.
        rng=np.random.default_rng(np.random.SeedSequence([seed,TOPS.index(topology),20261129]))
        z2=rng.lognormal(mean=-LOG_SD**2/2,sigma=LOG_SD,size=len(ii))
        z3=rng.lognormal(mean=-LOG_SD**2/2,sigma=LOG_SD,size=len(triples))
        w2=physical.sigma2_true*z2/z2.mean();w3=physical.sigma3_true*z3/z3.mean()
        r0=rng_state.uniform(1-config.r0_spread,1+config.r0_spread,size=n)
        active=rng_state.random(shape)<config.perturbation_fraction
        local=rng_state.uniform(-config.perturbation_scale,config.perturbation_scale,size=shape)
        common=rng_state.uniform(-.35*config.perturbation_scale,.35*config.perturbation_scale,size=(shape[0],1))
        applied=np.maximum(common+active*local,-.65)
        growth=r0[None,:]+applied
        initial=rng_state.uniform(.15,.70,size=shape)
        clean,iterations,residuals=forward_solve(adjacency,triples,w2,w3,growth,initial,config,physical)
        noise_unit=rng_noise.standard_normal(shape)
        observed=np.maximum(clean+config.noise*clean.mean()*noise_unit,0)
        data={'X':observed,'U':applied,'X_clean':clean,'U_clean':applied,
              'R_total':growth,'r0_true':r0,'solver_iterations':iterations,'sample_residuals':residuals}
    data['true_edges_array']=np.column_stack((ii,jj)).astype(int)
    data['true_pair_weights']=w2;data['true_triple_weights']=w3
    data['true_triples_array']=np.asarray(triples,dtype=int)
    assert abs(w2.mean()-physical.sigma2_true)<1e-14
    assert abs(w3.mean()-physical.sigma3_true)<1e-14
    assert np.min(data['U'])>=-.65
    assert np.max(data['sample_residuals'])<=config.steady_tolerance
    # Check the weighted forward model against the unchanged physical design.
    design,target=rosr.build_unknown_baseline_joint_design(data['X_clean'],data['U_clean'],data['true_edges_array'],triples)
    beta=np.r_[data['r0_true'],physical.B_true,w2,w3]
    data['balance_design_max_error']=float(np.max(np.abs(target-design@beta)))
    assert data['balance_design_max_error']<=config.steady_tolerance
    return data

def truths(trial):
    data=trial['data']
    edges={tuple(map(int,e)):float(w) for e,w in zip(data['true_edges_array'],data['true_pair_weights'])}
    triples={tuple(map(int,e)):float(w) for e,w in zip(data['true_triples_array'],data['true_triple_weights'])}
    return edges,triples

def nrmse(estimate,truth):
    return float(np.sqrt(sum((estimate.get(e,0)-truth.get(e,0))**2 for e in estimate.keys()|truth.keys())/sum(w*w for w in truth.values())))

def record(label,output,trial,physical):
    w2,w3=truths(trial);n=len(trial['data']['r0_true'])
    edges=np.asarray(output['_edges'],dtype=int);triples=np.asarray(output['_triplets'],dtype=int)
    coef=np.asarray(output['_coefficients'],dtype=float)
    assert len(coef)==n+1+len(edges)+len(triples)
    est2={tuple(map(int,e)):float(w) for e,w in zip(edges,coef[n+1:n+1+len(edges)])}
    est3={tuple(map(int,e)):float(w) for e,w in zip(triples,coef[n+1+len(edges):])}
    selected=set(est3);true=set(w3)
    closed={e for e in true if all(p in w2 for p in itertools.combinations(e,2))}
    opened=true-closed
    tp=len(true&selected);fp=len(selected-true);fn=len(true-selected)
    weak={e for e,w in w3.items() if w<=np.quantile(list(w3.values()),.25)}
    metrics={'f1_3':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        'precision_3':tp/len(selected) if selected else 0.,'recall_3':tp/len(true),
        'TP_3':tp,'FP_3':fp,'FN_3':fn,'E3_hat':len(selected),
        'closed_true':len(closed),'nonclosed_true':len(opened),
        'closed_recovered':len(closed&selected),'nonclosed_recovered':len(opened&selected),
        'closed_recall':len(closed&selected)/len(closed),'nonclosed_recall':len(opened&selected)/len(opened),
        'weakest_quartile_recall':len(weak&selected)/len(weak),
        'w2_error':nrmse(est2,w2),'w3_error':nrmse(est3,w3),
        'baseline_error':float(np.linalg.norm(coef[:n]-trial['data']['r0_true'])/np.linalg.norm(trial['data']['r0_true'])),
        'B_error':abs(float(coef[n])-physical.B_true)/physical.B_true,
        'fit_nrmse':float(output['train_nrmse']),'elapsed_seconds':float(output['elapsed_seconds'])}
    for key in ['f1_3','precision_3','recall_3']:assert abs(metrics[key]-output[key])<1e-12
    return {'method':label,**metrics,'selected_edges':edges.tolist(),'selected_triples':triples.tolist(),
        'coefficients':coef.tolist(),'iteration_supports':output.get('_iteration_supports',[]),
        'history':output.get('closed_loop_history',[])}

def pool_audit(trial,pool):
    w2,w3=truths(trial);true=set(w3);pool={tuple(map(int,e)) for e in pool}
    closed={e for e in true if all(p in w2 for p in itertools.combinations(e,2))};opened=true-closed
    return {'size':len(pool),'closed_covered':len(closed&pool),'nonclosed_covered':len(opened&pool),
        'closed_coverage':len(closed&pool)/len(closed),'nonclosed_coverage':len(opened&pool)/len(opened)}

def run_case(topology,seed,regime,output_dir):
    global RESULTS, DATA
    RESULTS=Path(output_dir)
    DATA=RESULTS.parent/"observations"
    DATA.mkdir(parents=True,exist_ok=True)
    key=f'{topology}_{seed}_{regime}';path=RESULTS/f'{key}.json'
    expected=['SPCR','Closed-only'] if regime=='homogeneous' else list(METHODS)
    previous=json.loads(path.read_text()) if path.exists() else {}
    if set(previous.get('methods',{}))==set(expected):return {'case':key,'cached':True}
    start=time.perf_counter();cfg=configuration();physical=PhysicalConfig()
    paper_suite.generate_unknown_baseline_data=functools.partial(generate_data,regime=regime,seed=seed,topology=topology)
    trial=paper_suite._prepare_trial(cfg,physical,topology,seed,train_fraction=1.)
    data=trial['data'];w2,w3=truths(trial)
    inferred_edges={tuple(map(int,e)) for e in trial['edges_pool']}
    closed_pool=np.asarray([e for e in trial['triplets_pool'] if all(p in inferred_edges for p in itertools.combinations(e,2))],dtype=int).reshape(-1,3)
    snapshot={'topology':topology,'seed':seed,'regime':regime,'configuration':asdict(cfg),
        'physical':asdict(physical),'lognormal_log_sd':LOG_SD if regime!='homogeneous' else 0,
        'input_protocol':'independent_of_realized_node_baselines_common_floor_-0.65',
        'hashes':{name:digest(data[name]) for name in ['U','X','X_clean','r0_true','true_edges_array','true_triples_array']},
        'maximum_equilibrium_residual':float(np.max(data['sample_residuals'])),
        'balance_design_max_error':data['balance_design_max_error'],
        'meanfield_initial_baseline_error':float(np.linalg.norm(trial['meanfield']['r0_hat']-data['r0_true'])/np.linalg.norm(data['r0_true'])),
        'candidate_pools':{'broad':pool_audit(trial,trial['triplets_pool']),'closed_only':pool_audit(trial,closed_pool)},
        'weight_statistics':{name:{'mean':float(v.mean()),'sd':float(v.std(ddof=1)),'min':float(v.min()),'max':float(v.max()),'max_min_ratio':float(v.max()/v.min())} for name,v in [('pair',data['true_pair_weights']),('triple',data['true_triple_weights'])]},
        'methods':previous.get('methods',{})}
    np.savez_compressed(DATA/(key+'.npz'),**{name:data[name] for name in ['U','X','X_clean','r0_true','true_edges_array','true_triples_array','true_pair_weights','true_triple_weights','sample_residuals']},
        broad_candidates=trial['triplets_pool'],closed_only_candidates=closed_pool,inferred_pair_edges=trial['edges_pool'])
    atomic_json(path,snapshot)
    for label in expected:
        if label in snapshot['methods']:continue
        working=copy.deepcopy(trial)
        if label=='Closed-only':working['triplets_pool']=closed_pool.copy()
        method='Closed-loop' if label=='Closed-only' else METHODS[label]
        output=paper_suite.run_method(method,working,cfg,physical)
        result=record(label,output,trial,physical)
        if label=='Closed-only':
            allowed={tuple(map(int,e)) for e in closed_pool}
            assert set(map(tuple,result['selected_triples']))<=allowed,'Closed-only candidate restriction was bypassed'
            for support in result['iteration_supports']:
                if isinstance(support,dict) and 'triplets' in support:assert set(map(tuple,support['triplets']))<=allowed
        snapshot['methods'][label]=result
        snapshot['elapsed_total']=time.perf_counter()-start
        atomic_json(path,snapshot)
    return {'case':key,'elapsed':round(time.perf_counter()-start,1),
            'F1':{k:round(v['f1_3'],4) for k,v in snapshot['methods'].items()}}

def checks():
    cfg=configuration(n=3,m=5);p=PhysicalConfig()
    A=np.array([[0,1,0],[1,0,1],[0,1,0]])
    triples=np.array([[0,1,2]]);R=np.full((5,3),1.1);X0=np.full((5,3),.3)
    w2=np.array([.03,.08]);w3=np.array([.027])
    X,it,res=forward_solve(A,triples,w2,w3,R,X0,cfg,p)
    U=R-np.ones((5,3));design,target=rosr.build_unknown_baseline_joint_design(X,U,np.array([[0,1],[1,2]]),triples)
    np.testing.assert_allclose(design@np.r_[np.ones(3),1.,w2,w3],target,atol=cfg.steady_tolerance,rtol=0)
    # Homogeneous specialization agrees with the original forward solver.
    y,_,_=forward_solve(A,triples,np.full(2,.05),np.full(1,.02),R,X0,cfg,p)
    z,_,_=steady_state.simulate_states(A,triples,R,X0,cfg,p)
    np.testing.assert_allclose(y,z,atol=1e-12,rtol=0)
    assert nrmse({(0,1):.3},{(0,1):.3})==0
    assert nrmse({}, {(0,1):.3})==1
    return {'weighted_forward_matches_original_balance':True,'uniform_specialization_matches_original_solver':True,'full_space_error_zero_and_missing_cases':True}

