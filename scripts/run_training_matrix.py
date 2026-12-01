"""Sequential GPU runs; completed records are reused, partial runs fail visibly."""
import argparse
import hashlib
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo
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
    parser.add_argument('--rerun',action='store_true',help='Archive existing evidence locally and perform fresh runs')
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/stage34.json').read_text())
    if args.followup:
        config['variants']=list(json.loads((ROOT/'configs/stage34-followup.json').read_text())['variants'])
    archive=ROOT/'runs/repeated-evidence'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    log_dir=ROOT/'runs/stage34_logs'
    log_dir.mkdir(parents=True,exist_ok=True)
    for seed in config['seeds']:
        for variant in config['variants']:
            name=f'{variant}_seed{seed}'
            folder=OUT/'training'/name
            record=folder/'run.json'
            if record.exists() and args.rerun:
                (archive/'training').mkdir(parents=True,exist_ok=True)
                shutil.move(str(folder),str(archive/'training'/name))
                for split in ('dev','report'):
                    old=OUT/'evaluations'/(name+'_'+split+'320')
                    if old.exists():
                        (archive/'evaluations').mkdir(exist_ok=True)
                        shutil.move(str(old),str(archive/'evaluations'/old.name))
            elif record.exists() and json.loads(record.read_text())['status']=='completed':
                data=json.loads(record.read_text())
                checkpoint=ROOT/data['best_checkpoint']
                if not checkpoint.exists() or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=data['best_checkpoint_sha256']:
                    raise SystemExit(f'{name}: published evidence exists but checkpoint is missing/changed. Download release checkpoints, or use --rerun for fresh training.')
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
