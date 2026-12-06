"""Offline integrity and result audit. Uses Python's standard library only."""
import ast
import builtins
import hashlib
import json
import math
from pathlib import Path
import symtable

ROOT=Path(__file__).resolve().parents[1]


def support(values):
    result={tuple(sorted(x)) for x in values}
    assert len(result)==len(values),'Duplicate support entries'
    return result


def scores(row,true,selected):
    tp=len(true & selected);fp=len(selected-true);fn=len(true-selected)
    assert (tp,fp,fn)==tuple(row[x] for x in ('TP_3','FP_3','FN_3'))
    expected={'precision_3':tp/(tp+fp) if tp+fp else 0.,
              'recall_3':tp/(tp+fn) if tp+fn else 0.,
              'f1_3':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}
    for key,value in expected.items():assert math.isclose(row[key],value,rel_tol=1e-10,abs_tol=1e-12),key


def audit():
    py=list((ROOT/'src').rglob('*.py'))+list((ROOT/'tools').glob('*.py'))
    for path in py:
        text=path.read_text(encoding='utf-8')
        ast.parse(text,filename=str(path))
        compile(text,str(path),'exec')
        if ROOT/'src' in path.parents:
            assert 'designed_u_positive' not in text,str(path)
        # No undefined module globals in function scopes. Nested scopes and
        # comprehensions are included without importing numerical libraries.
        table=symtable.symtable(text,str(path),'exec')
        module={s.get_name() for s in table.get_symbols()}|set(dir(builtins))|{'__file__','__name__','__package__'}
        def walk(t):
            for child in t.get_children():
                for s in child.get_symbols():
                    if s.is_referenced() and s.is_global():
                        assert s.get_name() in module,(path.name,'undefined global',s.get_name())
                walk(child)
        walk(table)
    main={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in (ROOT/'reference/results/main').glob('*.json')}
    ext={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in (ROOT/'reference/results/extended').glob('*.json')}
    cw={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in (ROOT/'reference/results/candidate_weight').glob('*.json')}
    assert (len(main),len(ext),len(cw))==(30,650,60)
    fits=0
    for row in main.values():
        assert len(row['methods'])==4
        for result in row['methods']:
            tp,fp,fn=(result[x] for x in ('TP_3','FP_3','FN_3'))
            assert math.isclose(result['f1_3'],2*tp/(2*tp+fp+fn),abs_tol=1e-12)
            fits+=1
    overlap=0
    for key,case in ext.items():
        spec=case['case'];cfg=case['configuration']
        assert cfg['data_mode']=='random_u_steady' and cfg['rosr_min_ends']==2
        assert cfg['closed_loop_max_iterations']==(8 if spec['kind']=='calibration' else 3)
        assert case['maximum_equilibrium_residual']<=cfg['steady_tolerance']
        true=support(case['true_triple_support'])
        for row in case['methods'].values():
            selected=support(row['selected_triples']);scores(row,true,selected)
            assert len(row['coefficients'])==case['nodes']+1+len(row['selected_edges'])+len(selected)
            assert all(math.isfinite(v) and v>=0 for v in row['coefficients'])
            fits+=1
        if spec['kind']=='sweep' and spec['m']==300 and spec['coverage']==.7 and spec['noise']==.01:
            old=next(r for r in main[f"{spec['topology']}_{spec['seed']}"]['methods'] if r['method']=='SPCR')
            for field in ('f1_3','precision_3','recall_3'):
                assert math.isclose(old[field],case['methods']['SPCR'][field],abs_tol=1e-12)
            overlap+=1
        if spec['kind']=='calibration':
            short=ext[f"{spec['topology']}_{spec['seed']}_M300_cov070_noise40dB"]
            assert short['input_sha256']==case['input_sha256']
            for earlier,later in zip(short['history'],case['history']):
                for field,value in earlier.items():
                    if isinstance(value,(float,int)):
                        assert math.isclose(value,later[field],rel_tol=1e-10,abs_tol=1e-12)
                    else:assert value==later[field]
    assert overlap==30
    paired=0
    for case in cw.values():
        assert case['maximum_equilibrium_residual']<=5e-8
        for label,row in case['methods'].items():
            tp,fp,fn=(row[x] for x in ('TP_3','FP_3','FN_3'))
            assert math.isclose(row['f1_3'],2*tp/(2*tp+fp+fn),abs_tol=1e-12)
            assert len(row['coefficients'])==50+1+len(row['selected_edges'])+len(row['selected_triples'])
            assert all(math.isfinite(v) and v>=0 for v in row['coefficients'])
            pool='closed_only' if label=='Closed-only' else 'broad'
            if label in ('SPCR','Closed-only'):
                for kind in ('closed','nonclosed'):
                    assert row[kind+'_recall']<=case['candidate_pools'][pool][kind+'_coverage']+1e-12
            fits+=1
        if case['regime']=='homogeneous':
            other=cw[f"{case['topology']}_{case['seed']}_heterogeneous"]
            for key in ('U','r0_true','true_edges_array','true_triples_array'):
                assert case['hashes'][key]==other['hashes'][key]
            paired+=1
    assert paired==30 and fits==1100
    manifest=ROOT/'docs/file_manifest.json'
    hashes_checked=0
    if manifest.exists():
        for item in json.loads(manifest.read_text(encoding='utf-8')):
            assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
            hashes_checked+=1
    return {'python_files_parsed':len(py),'reference_case_records':740,'method_records':fits,
            'main_extended_overlaps_checked':overlap,'paired_weight_cases_checked':paired,
            'file_hashes_checked':hashes_checked,'fresh_experiments_run_by_this_audit':0}


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
