"""Portable manuscript entry point. Numerical imports happen after CLI parsing."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import time

ROOT=Path(__file__).resolve().parents[2]


def atomic_json(path, value):
    """Retry transient Windows file locks, without changing numerical work."""
    path=Path(path)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    for attempt in range(12):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==11:raise
            time.sleep(.05*(attempt+1))


def fingerprint():
    hashes={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'src/spcr').rglob('*.py'))}
    hashes['data/semi_real/contact-high-school.json']=hashlib.sha256(
        (ROOT/'data/semi_real/contact-high-school.json').read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),hashes


def worker(suite,key,spec,output,signature):
    # A process owns its data-generator override; no concurrent threaded calls.
    if suite=='main':
        from .experiments.main import run_case
        value=run_case(spec['topology'],spec['seed'])
        atomic_json(Path(output)/(key+'.json'),value)
        return key
    if suite=='extended':
        from .experiments.extended import run_one
        return run_one(key,spec,output,signature)
    from .experiments.candidate_weight import run_case
    return run_case(spec['topology'],spec['seed'],spec['regime'],output)


def run(args):
    import numpy, scipy, networkx
    output=args.output.resolve() if args.output else ROOT/'runs'/args.suite
    if output==ROOT/'reference' or ROOT/'reference' in output.parents:
        raise ValueError('Reference results are read-only; select a runs directory.')
    output.mkdir(parents=True,exist_ok=True)
    signature,hashes=fingerprint()
    manifest=output/'manifest.json'
    environment={'python':platform.python_version(),'numpy':numpy.__version__,
                 'scipy':scipy.__version__,'networkx':networkx.__version__}
    if manifest.exists():
        old=json.loads(manifest.read_text(encoding='utf-8'))
        if old['source_fingerprint']!=signature or old['suite']!=args.suite or old['environment']!=environment:
            raise ValueError('Source/environment changed. Use a new output directory.')
    elif list(output.glob('*.json')):
        raise ValueError('Unmanifested results found. Use a new output directory.')
    atomic_json(manifest,{'suite':args.suite,'source_fingerprint':signature,'source_hashes':hashes,
                          'environment':environment,'workers':args.workers})
    if args.suite=='main':
        specs={f'{top}_{seed}':{'topology':top,'seed':seed}
               for seed in range(2026,2036) for top in ('ER','BA','WS')}
    elif args.suite=='extended':
        from .experiments.extended import cases
        specs=cases()
        if args.kind!='all':specs={k:v for k,v in specs.items() if v['kind']==args.kind}
    else:
        specs={f'{top}_{seed}_{regime}':{'topology':top,'seed':seed,'regime':regime}
               for seed in range(2026,2036) for top in ('ER','BA','WS')
               for regime in ('homogeneous','heterogeneous')}
    if args.cases:
        unknown=set(args.cases)-set(specs)
        if unknown:raise ValueError('Unknown or filtered case identifiers: '+', '.join(sorted(unknown)))
        specs={key:specs[key] for key in args.cases}
    if args.smoke:
        key={'main':'ER_2026','extended':'ER_2026_M300_cov070_noise40dB',
             'candidate-weight':'ER_2026_homogeneous'}[args.suite]
        if key not in specs:raise ValueError('--smoke requires --kind all or sweep.')
        specs={key:specs[key]}
    pending={}
    for key,spec in specs.items():
        target=output/(key+'.json')
        if not target.exists():
            pending[key]=spec
            continue
        record=json.loads(target.read_text(encoding='utf-8'))
        if args.suite=='extended':
            if record.get('source_fingerprint')!=signature or record.get('case')!=spec:
                raise ValueError('Cached extended case mismatch: '+key)
        elif args.suite=='main':
            if record.get('topology')!=spec['topology'] or record.get('seed')!=spec['seed']:
                raise ValueError('Cached main case mismatch: '+key)
            if {r['method'] for r in record.get('methods',[])}!={'SPCR','NNLS','Signal Lasso','SINDy'}:
                raise ValueError('Incomplete main case: '+key)
        else:
            expected={'SPCR','Closed-only'} if spec['regime']=='homogeneous' else {'SPCR','NNLS','Signal Lasso','SINDy'}
            if set(record.get('methods',{}))!=expected:
                pending[key]=spec
    print(json.dumps({'cases':len(specs),'pending':len(pending),'output':str(output)}),flush=True)
    failures=[]
    if args.workers==1:
        for key,spec in pending.items():
            try:print(worker(args.suite,key,spec,str(output),signature),flush=True)
            except Exception as exc:failures.append({'case':key,'error':repr(exc)})
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs={pool.submit(worker,args.suite,k,v,str(output),signature):k for k,v in pending.items()}
            for future in as_completed(jobs):
                try:print(future.result(),flush=True)
                except Exception as exc:failures.append({'case':jobs[future],'error':repr(exc)})
    atomic_json(output/'status.json',{'requested_cases':len(specs),'failed_cases':failures,
                                      'successful_cases':len(specs)-len(failures)})
    if failures:raise SystemExit(json.dumps(failures))


def main():
    parser=argparse.ArgumentParser(description='SPCR paper experiments and numerical summaries')
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('run')
    p.add_argument('suite',choices=('main','extended','candidate-weight'))
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cases',nargs='+',help='Run only the specified exact case identifiers')
    p.add_argument('--kind',choices=('all','sweep','calibration','cross'),default='all')
    p.add_argument('--output',type=Path)
    p=commands.add_parser('summarize')
    p.add_argument('--input-root',type=Path,default=ROOT/'reference/results')
    p.add_argument('--output',type=Path,default=ROOT/'runs/tables')
    commands.add_parser('check',help='Small weighted-forward physical consistency check; no full experiments')
    args=parser.parse_args()
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    if args.command=='run':
        if args.workers<1:parser.error('--workers must be positive')
        if args.smoke and args.cases:parser.error('Choose either --smoke or --cases.')
        run(args)
    elif args.command=='summarize':
        from .summary import summarize_all
        summarize_all(args.input_root,args.output)
    else:
        from .experiments.candidate_weight import checks
        print(json.dumps(checks(),indent=2))
