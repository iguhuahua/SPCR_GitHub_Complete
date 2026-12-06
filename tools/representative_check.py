"""Run four exact paper cases, compare archives, then check measured-data API.

This is a selected-case regression check, not the full ten-seed experiment.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
CASES=[('main','BA_2026','main'),
       ('extended','cross_BA_2026','extended'),
       ('candidate-weight','BA_2026_homogeneous','candidate_weight'),
       ('candidate-weight','BA_2026_heterogeneous','candidate_weight')]
STRUCTURAL=('f1_3','precision_3','recall_3','TP_3','FP_3','FN_3','E3_hat')
PARAMETERS=('baseline_error','B_error','w2_error','w3_error')


def compare(old,new,fields,label,checks):
    for key in fields:
        if key not in old:continue
        assert key in new,(label,'missing',key)
        a,b=old[key],new[key]
        structural=key in STRUCTURAL or key.endswith('_recall')
        rel,absolute=(1e-12,1e-12) if structural else (1e-6,1e-8)
        assert math.isclose(float(a),float(b),rel_tol=rel,abs_tol=absolute),(label,key,a,b)
        checks.append({'field':label+'.'+key,'reference':a,'rerun':b,'absolute_difference':abs(a-b)})


def compare_selected(old,new,label,checks):
    for key in ('selected_edges','selected_triples'):
        assert {tuple(x) for x in old[key]}=={tuple(x) for x in new[key]},(label,key)
    assert len(old['coefficients'])==len(new['coefficients']),(label,'coefficient dimension')
    # A coefficient belongs to its support row. Equal support sets can have
    # different row orders across Python/library versions. Align by physical
    # parameter identity; comparing raw vector positions would be incorrect.
    def labelled(row):
        edges,trips,coef=row['selected_edges'],row['selected_triples'],row['coefficients']
        n=len(coef)-len(edges)-len(trips)-1
        values={('baseline',i):v for i,v in enumerate(coef[:n])}
        values[('B',)]=coef[n]
        values.update({('pair',*tuple(sorted(s))):v for s,v in zip(edges,coef[n+1:n+1+len(edges)])})
        values.update({('triple',*tuple(sorted(s))):v for s,v in zip(trips,coef[n+1+len(edges):])})
        assert len(values)==len(coef),(label,'duplicate support rows')
        return values
    previous,current=labelled(old),labelled(new)
    assert previous.keys()==current.keys(),(label,'parameter identities')
    maximum=max(abs(previous[k]-current[k]) for k in previous)
    assert all(math.isclose(previous[k],current[k],rel_tol=1e-6,abs_tol=1e-8) for k in previous),(label,'coefficients',maximum)
    checks.append({'field':label+'.supports_and_coefficients','supports_equal':True,
                   'coefficients_aligned_by_parameter_identity':True,
                   'pair_array_order_equal':old['selected_edges']==new['selected_edges'],
                   'triple_array_order_equal':old['selected_triples']==new['selected_triples'],
                   'maximum_coefficient_difference':maximum})


def compare_case(suite,key,folder,output):
    old=json.loads((ROOT/'reference/results'/folder/(key+'.json')).read_text(encoding='utf-8'))
    new=json.loads((output/folder/(key+'.json')).read_text(encoding='utf-8'))
    checks=[]
    if suite=='main':
        previous={r['method']:r for r in old['methods']};current={r['method']:r for r in new['methods']}
        assert previous.keys()==current.keys()
        for name in previous:compare(previous[name],current[name],STRUCTURAL+PARAMETERS,name,checks)
        for name in ('joint','fixed'):
            select=lambda rows:next(r for r in rows if r['solver']=='positive_part' and r['baselines']==name)
            compare(select(old['refits']),select(new['refits']),('w3_error',),'refit.'+name,checks)
        a=next(r for r in old['modules'] if r['method']=='No structure feedback')
        b=next(r for r in new['modules'] if r['method']=='No structure feedback')
        compare(a,b,STRUCTURAL+PARAMETERS,'no_structure_feedback',checks)
    else:
        assert old['methods'].keys()==new['methods'].keys()
        for name in old['methods']:
            fields=STRUCTURAL+PARAMETERS+('closed_recall','nonclosed_recall','weakest_quartile_recall','r0_rmse','B_abs_error','sigma2_abs_error','sigma3_abs_error')
            compare(old['methods'][name],new['methods'][name],fields,name,checks)
            compare_selected(old['methods'][name],new['methods'][name],name,checks)
        if suite=='extended':
            assert old['input_sha256']==new['input_sha256']
            assert old['true_edge_support']==new['true_edge_support']
            assert old['true_triple_support']==new['true_triple_support']
        else:
            for field in ('U','r0_true','true_edges_array','true_triples_array'):
                assert old['hashes'][field]==new['hashes'][field],(key,field)
            assert old['candidate_pools']==new['candidate_pools']
    return {'suite':suite,'case':key,'passed':True,'checks':checks}


def api_check(output):
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    from spcr import reconstruct
    data=np.load(output/'observations/BA_2026_homogeneous.npz')
    actual=reconstruct(data['X'],data['U'])
    original=json.loads((output/'candidate_weight/BA_2026_homogeneous.json').read_text(encoding='utf-8'))['methods']['SPCR']
    assert {tuple(x) for x in actual['edges']}=={tuple(x) for x in original['selected_edges']}
    assert {tuple(x) for x in actual['triples']}=={tuple(x) for x in original['selected_triples']}
    np.testing.assert_allclose(actual['coefficients'],original['coefficients'],rtol=1e-6,atol=1e-8)
    return {'passed':True,'case':'BA_2026_homogeneous','ground_truth_supplied_to_API':False,
            'maximum_coefficient_difference':float(np.max(np.abs(actual['coefficients']-original['coefficients'])))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/representative_check_v1')
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if ROOT/'reference'==output or ROOT/'reference' in output.parents:raise ValueError('Select a new runs directory.')
    report={'scope':'four representative paper cases; not the full experiment suite','cases':[],
            'tolerances':{'support_metrics_atol':1e-12,'other_metrics_and_coefficients_rtol':1e-6,'other_metrics_and_coefficients_atol':1e-8}}
    start=time.perf_counter()
    report_file=output/'report.json'
    def save():
        report['elapsed_seconds']=time.perf_counter()-start
        report_file.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    try:
        for suite,key,folder in CASES:
            print('START',suite,key,flush=True)
            # Exercise Windows process spawning once, and the serial path for
            # the other cases. No ten-seed sweep is selected.
            workers='2' if suite=='main' else '1'
            cmd=[sys.executable,'-I',str(ROOT/'tools/run_from_source.py'),'run',suite,
                 '--cases',key,'--workers',workers,'--output',str(output/folder)]
            subprocess.run(cmd,cwd=str(ROOT),check=True)
            result=compare_case(suite,key,folder,output)
            report['cases'].append(result);save()
            print('MATCHED',key,flush=True)
        print('START measured-data API consistency check',flush=True)
        report['measured_data_API']=api_check(output)
        report['passed']=True
        save();print('ALL REPRESENTATIVE CHECKS PASSED',flush=True)
    except BaseException as exc:
        report['passed']=False;report['error']=repr(exc);save()
        raise


if __name__=='__main__':main()
