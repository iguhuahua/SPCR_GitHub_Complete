"""Run the tiny physical-model check from an uninstalled source checkout."""
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spcr.experiments.candidate_weight import checks
import json

if __name__=='__main__':
    print(json.dumps(checks(),indent=2))
