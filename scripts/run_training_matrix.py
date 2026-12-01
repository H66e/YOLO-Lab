"""Sequential GPU runs; completed records are reused, partial runs fail visibly."""
import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/stage34'
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--followup',action='store_true')
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/stage34.json').read_text())
    if args.followup:
        config['variants']=list(json.loads((ROOT/'configs/stage34-followup.json').read_text())['variants'])
    log_dir=ROOT/'runs/stage34_logs'
    log_dir.mkdir(parents=True,exist_ok=True)
    for seed in config['seeds']:
        for variant in config['variants']:
            name=f'{variant}_seed{seed}'
            folder=OUT/'training'/name
            record=folder/'run.json'
            if record.exists() and json.loads(record.read_text())['status']=='completed':
                print(f'SKIP completed {name}',flush=True)
                continue
            print(f'START {name}',flush=True)
            log=log_dir/(name+'.txt')
            with log.open('w') as f:
                code=subprocess.call([sys.executable,'scripts/train_experiment.py','--variant',variant,'--seed',str(seed)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            if code:
                print(log.read_text()[-6000:],flush=True)
                raise SystemExit(code)
            (folder/'training.log.gz').write_bytes(gzip.compress(log.read_bytes(),mtime=0))
            print(f'COMPLETE {name}',flush=True)
