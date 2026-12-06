from pathlib import Path
import os, json,math,argparse,hashlib
import numpy as np
import pandas as pd
from scipy.stats import t

R=None
OUT=None
TOPS=['ER','BA','WS'];METHODS=['SPCR','NNLS','Signal Lasso','SINDy']
COLORS={'SPCR':'#ff7f0e','Closed-only':'#1f77b4','NNLS':'#1f77b4','Signal Lasso':'#2ca02c','SINDy':'#9467bd'}
FIELDS=['f1_3','precision_3','recall_3','closed_recall','nonclosed_recall','w2_error','w3_error','baseline_error','B_error','weakest_quartile_recall']

def mean_ci(a):
    a=np.asarray(a,dtype=float);mean=float(a.mean());sd=float(a.std(ddof=1))
    half=float(t.ppf(.975,len(a)-1)*sd/np.sqrt(len(a)))
    return {'mean':mean,'sd':sd,'ci_low':mean-half,'ci_high':mean+half,'n':len(a)}

def read_results(strict=True):
    records=[];cases=[]
    for p in sorted(R.glob('*.json')):
        if p.name in ('manifest.json','status.json'):continue
        c=json.loads(p.read_text());cases.append(c)
        for label,result in c['methods'].items():
            row={key:result[key] for key in FIELDS}
            row.update({key:result[key] for key in ['TP_3','FP_3','FN_3','closed_true','nonclosed_true','closed_recovered','nonclosed_recovered','elapsed_seconds']})
            row.update(topology=c['topology'],seed=c['seed'],regime=c['regime'],method=label)
            for typ in ['broad','closed_only']:
                for key,val in c['candidate_pools'][typ].items():row[typ+'_'+key]=val
            records.append(row)
    df=pd.DataFrame(records)
    if strict:
        assert len(cases)==60 and len(df)==180,(len(cases),len(df))
        assert all(len(g)==10 for _,g in df.groupby(['regime','topology','method']))
        for c in cases:
            for label,output in c['methods'].items():
                if label not in ['SPCR','Closed-only']:continue
                pooltype='closed_only' if label=='Closed-only' else 'broad'
                for kind in ['closed','nonclosed']:
                    assert output[kind+'_recall']<=c['candidate_pools'][pooltype][kind+'_coverage']+1e-12
        for top in TOPS:
            for seed in range(2026,2036):
                homo=next(c for c in cases if (c['topology'],c['seed'],c['regime'])==(top,seed,'homogeneous'))
                heter=next(c for c in cases if (c['topology'],c['seed'],c['regime'])==(top,seed,'heterogeneous'))
                for key in ['U','r0_true','true_edges_array','true_triples_array']:assert homo['hashes'][key]==heter['hashes'][key]
                assert homo['hashes']['X_clean']!=heter['hashes']['X_clean']
                assert max(homo['maximum_equilibrium_residual'],heter['maximum_equilibrium_residual'])<=5e-8
    return df,cases

def summaries(df):
    rows=[]
    for (regime,top,method),g in df.groupby(['regime','topology','method'],sort=False):
        row={'regime':regime,'topology':top,'method':method,'n':len(g)}
        for field in FIELDS:
            for k,v in mean_ci(g[field]).items():
                if k!='n':row[field+'_'+k]=v
        rows.append(row)
    return pd.DataFrame(rows)

def differences(df):
    rows=[]
    for top in TOPS:
        h=df[(df.topology==top)&(df.regime=='homogeneous')]
        a=h[h.method=='SPCR'].set_index('seed')
        b=h[h.method=='Closed-only'].set_index('seed')
        for field in FIELDS:
            diff=a[field]-b[field]
            rows.append({'comparison':'SPCR minus Closed-only','topology':top,'metric':field,**mean_ci(diff)})
        heter=df[(df.topology==top)&(df.regime=='heterogeneous')]
        c=heter[heter.method=='SPCR'].set_index('seed')
        for label in METHODS[1:]:
            b=heter[heter.method==label].set_index('seed')
            for field in FIELDS:
                rows.append({'comparison':'Heterogeneous SPCR minus '+label,'topology':top,'metric':field,**mean_ci(c[field]-b[field])})
        for field in [f for f in FIELDS if f!='weakest_quartile_recall']:
            rows.append({'comparison':'SPCR heterogeneous minus homogeneous','topology':top,'metric':field,**mean_ci(c[field]-a[field])})
    return pd.DataFrame(rows)




