"""Memorization diagnostic on eight training images; never a generalization benchmark."""
import csv
import gzip
import json
import random
import shutil
import sys
from pathlib import Path
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import init_seeds
from experiment_utils import ROOT, now, sha, write_json
sys.path.insert(0,str(ROOT))
from lab.trainer import SeededDetectionTrainer
from train_experiment import state_hash

OUT=ROOT/'artifacts/round3/overfit'


def main():
    protocol=json.loads((ROOT/'configs/round3.json').read_text())['overfit']
    OUT.mkdir(parents=True,exist_ok=False)
    source=json.loads((ROOT/'artifacts/stage34/data-manifest.json').read_text())
    eligible=[]
    for item in sorted(source['train'],key=lambda x:x['id']):
        p=ROOT/item['label_path']
        rows=[row for row in p.read_text().splitlines() if row.strip()] if p.exists() else []
        if 1<=len(rows)<=5:
            assert sha(p)==item['label_sha256'] and sha(ROOT/item['path'])==item['sha256']
            eligible.append({**item,'boxes':len(rows)})
    chosen=sorted(random.Random(42).sample(eligible,8),key=lambda x:x['id'])
    manifest={'selection':protocol['selection'],'eligible_images':len(eligible),'images':chosen,
              'boxes':sum(x['boxes'] for x in chosen),'purpose':'same-image memorization diagnostic, not generalization'}
    write_json(OUT/'data-manifest.json',manifest)
    data_dir=ROOT/'data/round3-overfit';data_dir.mkdir(exist_ok=True)
    listing=data_dir/'images.txt';listing.write_text(''.join(str(ROOT/x['path'])+'\n' for x in chosen))
    names=json.loads((ROOT/'data/stage34/dataset.yaml').read_text())['names']
    data_config=data_dir/'dataset.yaml'
    write_json(data_config,{'path':str(ROOT/'data'),'train':str(listing),'val':str(listing),'names':names})
    torch.set_num_threads(4)
    init_seeds(42,deterministic=True)
    model=YOLO('yolov13n.yaml')
    record={'started_at':now(),'status':'running','protocol_sha256':sha(ROOT/'configs/round3.json'),
            'script_sha256':sha(__file__),'data_manifest_sha256':sha(OUT/'data-manifest.json')}
    def initialized(trainer):
        record['initial_state_sha256']=state_hash(trainer.model)
        record['batches_per_epoch']=len(trainer.train_loader)
        record['train_loader_seed']=trainer.train_loader.generator.initial_seed()
        assert len(trainer.train_loader)==1 and len(trainer.train_loader.dataset)==8
        write_json(OUT/'run.json',record)
    model.add_callback('on_pretrain_routine_end',initialized)
    keys=['epochs','batch','nbs','imgsz','optimizer','lr0','lrf','weight_decay','warmup_epochs','mosaic','mixup',
          'copy_paste','hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear','perspective',
          'flipud','fliplr','bgr','close_mosaic','amp','workers','seed']
    kwargs={k:protocol[k] for k in keys}
    model.train(trainer=SeededDetectionTrainer,data=str(data_config),**kwargs,device='0',
                deterministic=True,patience=0,plots=False,val=True,save=True,pretrained=False,
                project=str(ROOT/'runs/round3-overfit'),name='scratch8',exist_ok=False)
    trainer=model.trainer
    shutil.copy2(trainer.csv,OUT/'results.csv');shutil.copy2(trainer.save_dir/'args.yaml',OUT/'args.yaml')
    # Deliberately use final weights rather than the best training-image epoch.
    final=YOLO(str(trainer.last))
    metrics=final.val(data=str(data_config),imgsz=320,batch=8,device='0',workers=0,
                      half=False,conf=0.001,iou=0.7,max_det=300,plots=False,save_json=True,
                      project=str(ROOT/'runs/round3-overfit'),name='final-check',exist_ok=False)
    predictions=metrics.save_dir/'predictions.json'
    raw=predictions.read_bytes() if predictions.exists() else b'[]'
    (OUT/'predictions.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    values={k:float(v) for k,v in metrics.results_dict.items()}
    rows=list(csv.DictReader((OUT/'results.csv').open()))
    passed=values['metrics/mAP50(B)']>=0.95 and values['metrics/mAP50-95(B)']>=0.70
    record.update({'finished_at':now(),'status':'completed','epochs_completed':trainer.epoch+1,
                   'checkpoint':str(trainer.last.relative_to(ROOT)),'checkpoint_sha256':sha(trainer.last),
                   'metrics':values,'criterion':protocol['predefined_success'],'diagnostic_passed':passed,
                   'first_loss':{k:float(rows[0][k]) for k in ('train/box_loss','train/cls_loss','train/dfl_loss')},
                   'last_loss':{k:float(rows[-1][k]) for k in ('train/box_loss','train/cls_loss','train/dfl_loss')},
                   'prediction_sha256':__import__('hashlib').sha256(raw).hexdigest(),
                   'limitations':['same images used for training and evaluation','single seed','random initialization','no generalization claim']})
    write_json(OUT/'run.json',record)
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    main()
