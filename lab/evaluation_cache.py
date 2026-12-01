"""Fail-closed, content-verified evaluation cache. Completion marker is written last."""
import gzip
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path


class CacheMismatchError(RuntimeError):
    pass


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(descriptor):
    return hashlib.sha256(json.dumps(descriptor,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def atomic_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('w') as stream:
            json.dump(value,stream,indent=2,allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_cache(folder,descriptor):
    folder=Path(folder)
    if not folder.exists():
        return None
    try:
        marker=json.loads((folder/'cache.json').read_text())
        if marker['state']!='complete' or marker['fingerprint']!=fingerprint(descriptor) or marker['descriptor']!=descriptor:
            raise ValueError('conditions changed or run incomplete')
        expected={'metrics.json','predictions.json.gz'}
        if set(marker['files'])!=expected:
            raise ValueError('unexpected cache payload')
        for name,digest in marker['files'].items():
            if file_sha256(folder/name)!=digest:
                raise ValueError(f'{name} content changed')
        result=json.loads((folder/'metrics.json').read_text())
        raw=gzip.decompress((folder/'predictions.json.gz').read_bytes())
        if hashlib.sha256(raw).hexdigest()!=result['prediction_sha256']:
            raise ValueError('decompressed predictions changed')
        return result
    except (OSError,ValueError,KeyError,TypeError,EOFError) as error:
        raise CacheMismatchError(f'Cache rejected at {folder}: {error}. Use a new run name or explicitly refresh; old results are not evidence for these inputs.') from error


def begin_cache(folder,descriptor,refresh=False):
    folder=Path(folder)
    try:
        cached=load_cache(folder,descriptor)
        if cached is not None:
            return cached
    except CacheMismatchError:
        if not refresh:
            raise
        archived=folder.parent/'archive'/(folder.name+'-'+uuid.uuid4().hex[:12])
        archived.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(folder),str(archived))
    folder.mkdir(parents=True,exist_ok=False)
    atomic_json(folder/'cache.json',{'state':'running','fingerprint':fingerprint(descriptor),'descriptor':descriptor})
    return None


def finish_cache(folder,descriptor,result):
    folder=Path(folder)
    atomic_json(folder/'metrics.json',result)
    marker={'state':'complete','fingerprint':fingerprint(descriptor),'descriptor':descriptor,
            'files':{name:file_sha256(folder/name) for name in ('metrics.json','predictions.json.gz')}}
    atomic_json(folder/'cache.json',marker)
    return result
