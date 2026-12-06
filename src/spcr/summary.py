"""Generate numerical CSV tables from stored results; no rendering code."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

T975_DF9=2.2621571627409915


def write_csv(path,rows):
    if not rows:raise ValueError('No result rows for '+str(path))
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def grouped(rows,keys,metrics):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    out=[]
    for values,items in sorted(groups.items()):
        if len(items)!=10:raise ValueError('Each published group must contain ten seeds: '+str(values))
        record={**dict(zip(keys,values)),'n':len(items)}
        for metric in metrics:
            v=[float(x[metric]) for x in items];avg=mean(v);sd=stdev(v)
            half=T975_DF9*sd/math.sqrt(len(v))
            record.update({metric+'_mean':avg,metric+'_sd':sd,
                           metric+'_ci95_low':avg-half,metric+'_ci95_high':avg+half})
        out.append(record)
    return out


def summarize_main(folder,out):
    files=sorted(folder.glob('*.json'))
    records=[json.loads(p.read_text(encoding='utf-8')) for p in files if p.name not in ('manifest.json','status.json')]
    if len(records)!=30:raise ValueError('Main benchmark requires 30 completed cases.')
    rows=[];feedback=[];refits=[]
    for case in records:
        common={k:case[k] for k in ('topology','seed')}
        for method in case['methods']:
            rows.append({**common,**method,'initial_baseline_error':case['audit']['initial_baseline_error']})
        removed=next(x for x in case['modules'] if x['method']=='No structure feedback')
        feedback.append({**common,'precision_3':removed['precision_3'],'recall_3':removed['recall_3']})
        positive={r['baselines']:r['w3_error'] for r in case['refits'] if r['solver']=='positive_part'}
        refits.append({**common,'fixed_w3_error':positive['fixed'],'joint_w3_error':positive['joint'],
                       'paired_difference':positive['joint']-positive['fixed']})
    write_csv(out/'main_replicates.csv',rows)
    write_csv(out/'main_summary.csv',grouped(rows,('topology','method'),('f1_3','precision_3','recall_3','baseline_error','B_error','w2_error','w3_error')))
    write_csv(out/'no_structure_feedback.csv',feedback)
    write_csv(out/'fixed_support_replicates.csv',refits)
    write_csv(out/'fixed_support_table.csv',grouped(refits,('topology',),('fixed_w3_error','joint_w3_error','paired_difference')))
    paired=[]
    for row in feedback:
        full=next(x for x in rows if (x['topology'],x['seed'],x['method'])==(row['topology'],row['seed'],'SPCR'))
        paired.append({'topology':row['topology'],'seed':row['seed'],
                       'precision_change':full['precision_3']-row['precision_3'],
                       'recall_change':full['recall_3']-row['recall_3']})
    write_csv(out/'feedback_paired_summary.csv',grouped(paired,('topology',),('precision_change','recall_change')))


def summarize_all(input_root,output):
    root=Path(input_root).resolve();out=Path(output).resolve()
    if root==out or root in out.parents:raise ValueError('Write tables outside the input-result directory.')
    out.mkdir(parents=True,exist_ok=True)
    summarize_main(root/'main',out)
    from .experiments.extended_summary import main
    main(['--results',str(root/'extended'),'--output',str(out)])
    from .experiments import candidate_summary as c
    folder=root/'candidate_weight'
    if not folder.exists():folder=root/'candidate-weight'
    c.R=folder
    df,cases=c.read_results()
    df.to_csv(out/'candidate_weight_replicates.csv',index=False)
    c.summaries(df).to_csv(out/'candidate_weight_summary.csv',index=False)
    c.differences(df).to_csv(out/'candidate_weight_paired_differences.csv',index=False)
    print(json.dumps({'main_cases':30,'extended_cases':650,'candidate_weight_cases':60,'output':str(out)}))
