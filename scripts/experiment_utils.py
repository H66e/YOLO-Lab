"""Shared stage-3/4 bookkeeping and COCO evaluation, independent of checkpoint choice."""
import gzip
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from validate import SubsetValidator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/stage34'
sys.path.insert(0,str(ROOT))
from lab.evaluation_cache import begin_cache, finish_cache
from lab.attention import attention_backend
from evaluation_identity import evaluation_descriptor, clear_loader_caches
COCO_KEYS = ['AP','AP50','AP75','AP_small','AP_medium','AP_large','AR1','AR10','AR100','AR_small','AR_medium','AR_large']


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def verify_data():
    manifest = json.loads((OUT/'data-manifest.json').read_text())
    ids = []
    hashes = []
    for split in ('train','dev','report'):
        ids.append(set(x['id'] for x in manifest[split]))
        hashes.append(set(x['sha256'] for x in manifest[split]))
        for item in manifest[split]:
            assert sha(ROOT/item['path']) == item['sha256']
            if item.get('label_sha256'):
                assert sha(ROOT/item['label_path']) == item['label_sha256']
    assert all(not ids[i]&ids[j] and not hashes[i]&hashes[j] for i in range(3) for j in range(i+1,3))
    for split in ('dev','report'):
        assert sha(ROOT/manifest[f'{split}_annotation']) == manifest[f'{split}_annotation_sha256']
    return manifest


def coco_metrics(annotation, predictions, ids):
    gt = COCO(str(annotation))
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {'images': gt.dataset['images'], 'categories':gt.dataset['categories'], 'annotations':[]}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, 'bbox')
    evaluator.params.imgIds = sorted(ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return dict(zip(COCO_KEYS, map(float, evaluator.stats)))


def evaluate(checkpoint, split, name, imgsz=320, half=False, gates_off=False, backend="manual", refresh=False):
    manifest = verify_data()
    folder = OUT/'evaluations'/name
    settings={'imgsz':imgsz,'half':half,'batch':8,'rect':True,'conf':0.001,'iou':0.7,
              'max_det':300,'augment':False,'device':'0','workers':2,'backend':backend,'gates_off':gates_off}
    descriptor=evaluation_descriptor(checkpoint,ROOT/'data/stage34/dataset.yaml',
             'val' if split=='dev' else 'test',ROOT/manifest[f'{split}_annotation'],settings)
    cached=begin_cache(folder,descriptor,refresh=refresh)
    if cached is not None:
        print(f'Verified cache hit: {name}',flush=True)
        return cached
    clear_loader_caches(ROOT/'data/stage34/dataset.yaml','val' if split=='dev' else 'test')
    model = YOLO(str(checkpoint))
    if gates_off:
        import torch
        from ultralytics.nn.modules.block import FullPAD_Tunnel
        with torch.no_grad():
            for m in model.model.modules():
                if isinstance(m,FullPAD_Tunnel):
                    m.gate.zero_()
    t0 = now()
    with attention_backend(backend):
        metrics = model.val(validator=SubsetValidator, data=str(ROOT/'data/stage34/dataset.yaml'),
                            split='val' if split=='dev' else 'test', imgsz=imgsz, batch=8,
                            device='0', workers=2, conf=0.001, iou=0.7, max_det=300,
                            half=half, augment=False, rect=True, plots=False, save_json=True,
                            project=str(ROOT/'runs/stage34_eval'), name=name, exist_ok=False)
    prediction_path = metrics.save_dir/'predictions.json'
    predictions = json.loads(prediction_path.read_text()) if prediction_path.exists() else []
    ids = [x['id'] for x in manifest[split]]
    assert all(p['image_id'] in ids for p in predictions)
    result = {'started_at':t0, 'finished_at':now(), 'checkpoint':str(Path(checkpoint).resolve().relative_to(ROOT)),
              'checkpoint_sha256':sha(checkpoint), 'split':split, 'count':len(ids),
              'imgsz':imgsz,'half':half,'batch':8,'rect':True,'conf':0.001,'iou':0.7,'max_det':300,
              'gate_intervention':gates_off, 'backend':backend, 'framework':{k:float(v) for k,v in metrics.results_dict.items()},
              'coco':coco_metrics(ROOT/manifest[f'{split}_annotation'],predictions,ids),
              'prediction_count':len(predictions)}
    raw = json.dumps(predictions).encode()
    (folder/'predictions.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    result['prediction_sha256'] = hashlib.sha256(raw).hexdigest()
    return finish_cache(folder,descriptor,result)
