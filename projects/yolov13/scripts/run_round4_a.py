"""Serial subprocess budget guard; failures also consume the registered wall-time budget."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/round4-a'
MANAGED=[OUT,ROOT/'runs/round4-a',ROOT/'data/round4-a']


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def size(paths):
    return sum(p.stat().st_size for root in paths if root.exists() for p in root.rglob('*') if p.is_file())


def write(path,record):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,indent=2)+'\n')
    temporary.replace(path)


def run(name,command):
    limits=json.loads((ROOT/'configs/round4-a.json').read_text())['budget']
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.budget.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/'budget.json'
        ledger=json.loads(path.read_text()) if path.exists() else {'limits':limits,'jobs':[]}
        if any(j['status']=='running' for j in ledger['jobs']):
            raise RuntimeError('Unclosed job: inspect process and account its time before continuing')
        if any(j['name']==name for j in ledger['jobs']):
            raise ValueError('Choose a new name; previous budget records are immutable')
        used=sum(j['seconds'] for j in ledger['jobs'])
        remaining=limits['gpu_process_seconds']-used
        # Reserve enough for a checkpoint written between monitor polls.
        if remaining<=8 or size(MANAGED)>limits['managed_output_bytes']-100_000_000:
            raise RuntimeError('Registered experiment budget exhausted')
        entry={'name':name,'command':command,'started_at':now(),'status':'running'}
        ledger['jobs'].append(entry);write(path,ledger)
        log=OUT/(name+'.log')
        start=time.monotonic()
        peak=size(MANAGED)
        reason=None
        with log.open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                     start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
            try:
                while process.poll() is None:
                    elapsed=time.monotonic()-start
                    peak=max(peak,size(MANAGED))
                    if elapsed>=remaining-8 or peak>limits['managed_output_bytes']-100_000_000:
                        reason='time budget' if elapsed>=remaining-8 else 'disk reserve'
                        break
                    time.sleep(min(2,max(.01,remaining-elapsed)))
            finally:
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);process.wait()
                entry.update(seconds=time.monotonic()-start,finished_at=now(),
                             status='completed' if process.returncode==0 else 'failed',
                             returncode=process.returncode,stop_reason=reason,peak_managed_bytes=peak)
                write(path,ledger)
        with log.open('rb') as src, gzip.open(str(log)+'.gz','wb') as dest:
            import shutil
            shutil.copyfileobj(src,dest)
        log.unlink()
        ledger['gpu_process_seconds_used']=sum(j['seconds'] for j in ledger['jobs'])
        ledger['managed_bytes']=size(MANAGED)
        write(path,ledger)
        print(json.dumps(entry),flush=True)
        if process.returncode: raise SystemExit(process.returncode)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if not a.command:p.error('A subprocess command is required')
    run(a.name,a.command)
