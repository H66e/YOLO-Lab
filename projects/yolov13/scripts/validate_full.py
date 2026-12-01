"""Frozen full-val2017 comparison, with content-validated cache and per-class AP."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from validate import SubsetValidator,WEIGHT_SHA256
from experiment_utils import ROOT,now,sha,write_json,COCO_KEYS
from evaluation_identity import evaluation_descriptor, clear_loader_caches
from lab.attention import attention_backend
from lab.evaluation_cache import begin_cache,finish_cache,load_cache,fingerprint

OUT=ROOT/'artifacts/round3'


def evaluate_full(backend,refresh=False):
    config=json.loads((ROOT/'configs/round3.json').read_text())['full_validation']
    manifest=json.loads((OUT/'full-data-manifest.json').read_text())
    checkpoint=ROOT/'weights/yolov13n.pt'
    assert sha(checkpoint)==WEIGHT_SHA256
    annotation=ROOT/manifest['annotation']
    settings={k:config[k] for k in ['imgsz','batch','half','rect','conf','iou','max_det']}
    settings.update({'backend':backend,'split':'val','device':'0','workers':2,'augment':False,'seed':42})
    descriptor=evaluation_descriptor(checkpoint,ROOT/'data/round3-full/dataset.yaml','val',annotation,
                                     settings,[__file__])
    assert descriptor['dataset']['count']==5000
    assert sha(annotation)==manifest['annotation_sha256']
    assert len(manifest['images'])==5000
    for actual,expected in zip(descriptor['dataset']['images'],manifest['images']):
        assert actual['name']==Path(expected['path']).name and actual['image_sha256']==expected['sha256']
        assert actual['label_sha256']==expected['label_sha256']
    folder=OUT/'full-validation'/backend
    cached=begin_cache(folder,descriptor,refresh)
    if cached is not None:
        print('Verified full-validation cache hit:',backend,flush=True)
        return cached
    clear_loader_caches(ROOT/'data/round3-full/dataset.yaml','val')
    started=now()
    model=YOLO(str(checkpoint))
    with attention_backend(backend):
        metrics=model.val(validator=SubsetValidator,data=str(ROOT/'data/round3-full/dataset.yaml'),
                          **{k:v for k,v in settings.items() if k!='backend'},plots=False,save_json=True,
                          project=str(ROOT/'runs/round3-full'),name=backend,exist_ok=False)
    predictions_path=metrics.save_dir/'predictions.json'
    raw=predictions_path.read_bytes(); predictions=json.loads(raw)
    ids={im['id'] for im in manifest['images']}
    assert all(p['image_id'] in ids for p in predictions)
    gt=COCO(str(annotation));dt=gt.loadRes(predictions)
    evaluator=COCOeval(gt,dt,'bbox');evaluator.params.imgIds=sorted(ids)
    evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
    precision=evaluator.eval['precision']
    classes=[]
    for index,catid in enumerate(evaluator.params.catIds):
        v=precision[:,:,index,0,2];v=v[v>=0]
        classes.append({'id':int(catid),'name':gt.cats[catid]['name'],'AP':float(v.mean()) if v.size else None})
    result={'started_at':started,'finished_at':now(),'backend':backend,'dataset':'COCO val2017',
            'count':5000,'checkpoint_sha256':sha(checkpoint),'settings':settings,
            'coco':dict(zip(COCO_KEYS,map(float,evaluator.stats))), 'per_class':classes,
            'framework':{k:float(v) for k,v in metrics.results_dict.items()},
            'prediction_count':len(predictions),'prediction_sha256':hashlib.sha256(raw).hexdigest(),
            'cache_fingerprint':fingerprint(descriptor),
            'source_prediction':str(predictions_path.relative_to(ROOT)),
            'scope':'official checkpoint validation; no full-COCO training'}
    (folder/'predictions.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    finish_cache(folder,descriptor,result)
    assert load_cache(folder,descriptor)==result
    print('Persisted result and verified cache replay:',backend,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['manual','sdpa','both'],default='both')
    p.add_argument('--refresh-cache',action='store_true');args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    for backend in (['manual','sdpa'] if args.backend=='both' else [args.backend]):
        evaluate_full(backend,args.refresh_cache)
