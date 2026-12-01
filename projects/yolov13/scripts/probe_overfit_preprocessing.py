"""Post-hoc input-geometry probe; fixed final checkpoint, no extra training."""
import gzip
import hashlib
import json
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from experiment_utils import ROOT, now, sha, write_json

OUT=ROOT/'artifacts/round3/overfit-geometry'


def tensor_records(dataset):
    records=[]
    for i in range(len(dataset)):
        row=dataset[i]
        records.append({'name':Path(row['im_file']).name,'shape':list(row['img'].shape),
                        'tensor_sha256':hashlib.sha256(row['img'].numpy().tobytes()).hexdigest(),
                        'boxes':len(row['cls'])})
    return sorted(records,key=lambda x:x['name'])


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    checkpoint=ROOT/'runs/round3-overfit/scratch8/weights/last.pt'
    original=json.loads((ROOT/'artifacts/round3/overfit/run.json').read_text())
    assert sha(checkpoint)==original['checkpoint_sha256']
    config=ROOT/'data/round3-overfit/dataset.yaml'
    args=get_cfg(overrides=yaml.safe_load((ROOT/'artifacts/round3/overfit/args.yaml').read_text()))
    data=check_det_dataset(str(config))
    train=build_yolo_dataset(args,data['train'],8,data,mode='train',rect=False,stride=32)
    training=tensor_records(train)
    assert training==tensor_records(train),'Unexpected stochastic augmentation in this environment'
    torch.set_num_threads(4)
    results=[]
    for rect in (True,False):
        record={'rect':rect,'checkpoint_sha256':sha(checkpoint),'started_at':now()}
        class ProbeValidator(DetectionValidator):
            def build_dataset(self,*args,**kwargs):
                dataset=super().build_dataset(*args,**kwargs)
                record['validation_inputs']=tensor_records(dataset)
                return dataset
        model=YOLO(str(checkpoint))
        metrics=model.val(validator=ProbeValidator,data=str(config),imgsz=320,batch=8,rect=rect,
                          half=False,device='0',workers=0,conf=0.001,iou=0.7,max_det=300,
                          plots=False,save_json=True,project=str(ROOT/'runs/round3-overfit'),
                          name='geometry-rect-'+str(rect).lower(),exist_ok=False)
        record['metrics']={k:float(v) for k,v in metrics.results_dict.items()}
        record['finished_at']=now()
        record['input_pixels_match_training']=record['validation_inputs']==training
        raw=(metrics.save_dir/'predictions.json').read_bytes()
        (OUT/('predictions-rect-'+str(rect).lower()+'.json.gz')).write_bytes(gzip.compress(raw,mtime=0))
        record['prediction_sha256']=hashlib.sha256(raw).hexdigest()
        results.append(record)
    write_json(OUT/'results.json',{'script_sha256':sha(__file__),'training_inputs':training,'evaluations':results,
               'scope':'post-hoc same-image geometry sensitivity; original diagnostic remains failed; no generalization claim'})
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
