"""Retrieve experiment checkpoints from the release, checking every SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
from download import download
ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='all',help='Variant_seedNN without .pt, or all')
    p.add_argument('--stage',choices=['stage34','round3','round4-a'],default='stage34')
    a=p.parse_args()
    entries=json.loads((ROOT/'artifacts'/a.stage/'checkpoint-manifest.json').read_text())
    chosen=[e for e in entries if a.name=='all' or e['name']==a.name+'.pt']
    if not chosen:
        raise SystemExit('No matching checkpoint name in manifest')
    for item in chosen:
        dest=ROOT/item['source_path']
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest()!=item['sha256']:
            download(item['url'],dest,item['size_bytes'])
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==item['sha256'], 'Checkpoint hash mismatch'
        print('Verified:',item['name'])
