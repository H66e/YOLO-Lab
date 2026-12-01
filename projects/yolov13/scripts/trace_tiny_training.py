"""Observe assignments in the actual training forward; never replay a train-mode batch."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import torch
from ultralytics import YOLO
from ultralytics.data.augment import Albumentations
from ultralytics.utils.torch_utils import init_seeds
from experiment_utils import ROOT,now,sha,write_json
from evaluation_identity import runtime_identity,implementation_identity
from train_experiment import state_hash
sys.path.insert(0,str(ROOT))
from lab.attention import attention_backend
from lab.trainer import SeededDetectionTrainer


def main(seed,imgsz):
    protocol=json.loads((ROOT/'configs/round4-a.json').read_text())
    assert seed in protocol['diagnostic']['seeds'] and imgsz in protocol['diagnostic']['imgsz']
    name=f'seed{seed}-{imgsz}'
    out=ROOT/'artifacts/round4-a/training'/name
    out.mkdir(parents=True,exist_ok=False)
    manifest=ROOT/protocol['diagnostic']['data_manifest']
    chosen=json.loads(manifest.read_text())['images']
    for item in chosen:
        assert sha(ROOT/item['path'])==item['sha256']
        assert sha(ROOT/item['label_path'])==item['label_sha256']
    data_dir=ROOT/'data/round4-a';data_dir.mkdir(exist_ok=True)
    listing=data_dir/'tiny.txt';listing.write_text(''.join(str(ROOT/x['path'])+'\n' for x in chosen))
    data_config=data_dir/'tiny.yaml'
    names=json.loads((ROOT/'data/stage34/dataset.yaml').read_text())['names']
    write_json(data_config,{'path':str(ROOT/'data'),'train':str(listing),'val':str(listing),'names':names})
    torch.set_num_threads(4)
    init_seeds(seed,deterministic=True)
    model=YOLO('yolov13n.yaml')
    record={'started_at':now(),'status':'running','seed':seed,'imgsz':imgsz,
            'protocol_sha256':sha(ROOT/'configs/round4-a.json'),'script_sha256':sha(__file__),
            'manifest_sha256':sha(manifest),'implementation':implementation_identity([__file__,ROOT/'lab/trainer.py']),
            'runtime':runtime_identity(),'trace_position':'actual forward before optimizer update; step 1 has zero prior updates'}
    trace=gzip.open(out/'assignments.jsonl.gz','wt')
    order_hash=hashlib.sha256()
    counts={'forwards':0,'objects':0,'updates':0}
    class TracedTrainer(SeededDetectionTrainer):
        def preprocess_batch(self,batch):
            self.trace_filenames=[Path(p).name for p in batch['im_file']]
            order_hash.update(json.dumps(self.trace_filenames).encode())
            return super().preprocess_batch(batch)
        def optimizer_step(self):
            super().optimizer_step()
            counts['updates']+=1

    def initialized(trainer):
        record['initial_state_sha256']=state_hash(trainer.model)
        record['batches_per_epoch']=len(trainer.train_loader)
        record['train_loader_seed']=trainer.train_loader.generator.initial_seed()
        assert len(trainer.train_loader)==1 and len(trainer.train_loader.dataset)==8
        # Installing this optional package must not silently enable blur/color transforms.
        aug=trainer.train_loader.dataset.transforms
        alb=[x for x in aug.transforms if isinstance(x,Albumentations)]
        assert len(alb)==1 and alb[0].transform is None, 'Albumentations must be inactive for this protocol'
        record['albumentations_active']=False
        trainer.model.criterion=trainer.model.init_criterion()
        def capture(module,inputs,outputs):
            if not trainer.model.training:return
            scores,boxes,anchors,labels,gt,mask=inputs
            _,_,target_scores,fg,indices=outputs
            n,ng=gt.shape[:2]
            assigned=torch.zeros((n,ng),device=gt.device)
            weights=torch.zeros_like(assigned)
            assigned.scatter_add_(1,indices,fg.float())
            weights.scatter_add_(1,indices,target_scores.sum(-1)*fg)
            inside=module.select_candidates_in_gts(anchors,gt).bool()
            max_score=scores.amax(1).gather(1,labels.squeeze(-1).long())
            per_gt_score=scores.transpose(1,2).gather(1,labels.long().expand(-1,-1,scores.shape[1]))
            local_score=per_gt_score.masked_fill(~inside,0).amax(-1)
            values=torch.stack((labels.squeeze(-1),gt[:,:,2]-gt[:,:,0],gt[:,:,3]-gt[:,:,1],
                                inside.sum(-1),assigned,weights,max_score,local_score,mask.squeeze(-1)),dim=-1).cpu().tolist()
            objects=[]
            for b,rows in enumerate(values):
                for j,row in enumerate(rows):
                    cls,w,h,candidates,positive,weight,score,local,valid=row
                    if not valid:continue
                    objects.append({'image':trainer.trace_filenames[b],'gt_index':j,'class_id':int(cls),
                                    'width_px':w,'height_px':h,'candidate_anchors':int(candidates),
                                    'assigned_anchors':int(positive),'target_weight':weight,
                                    'max_class_score':score,'max_in_box_class_score':local})
            assert len(objects)==22
            counts['forwards']+=1;counts['objects']+=len(objects)
            assert counts['forwards']==trainer.epoch+1
            trace.write(json.dumps({'step':counts['forwards'],'prior_updates':counts['updates'],
                                    'sample_order':trainer.trace_filenames,'objects':objects})+'\n')
            if counts['forwards']%100==0:trace.flush()
        trainer.model.criterion.assigner.register_forward_hook(capture)
        write_json(out/'run.json',record)
    model.add_callback('on_pretrain_routine_end',initialized)
    old=json.loads((ROOT/'configs/round3.json').read_text())['overfit']
    keys=['epochs','batch','nbs','imgsz','optimizer','lr0','lrf','weight_decay','warmup_epochs','mosaic','mixup',
          'copy_paste','hsv_h','hsv_s','hsv_v','degrees','translate','scale','shear','perspective',
          'flipud','fliplr','bgr','close_mosaic','amp','workers','seed']
    kwargs={k:old[k] for k in keys};kwargs.update(seed=seed,imgsz=imgsz)
    started=time.perf_counter()
    try:
        with attention_backend('manual'):
            model.train(trainer=TracedTrainer,data=str(data_config),**kwargs,device='0',
                        deterministic=True,patience=0,plots=False,val=True,save=True,pretrained=False,
                        project=str(ROOT/'runs/round4-a'),name=name,exist_ok=False)
    finally:
        trace.close()
    record['training_call_seconds']=time.perf_counter()-started
    trainer=model.trainer
    assert counts=={'forwards':1000,'objects':22000,'updates':1000},counts
    shutil.copy2(trainer.csv,out/'results.csv');shutil.copy2(trainer.save_dir/'args.yaml',out/'args.yaml')
    evaluations=[]
    with attention_backend('manual'):
        for rect in (True,False):
            final=YOLO(str(trainer.last))
            metrics=final.val(data=str(data_config),imgsz=imgsz,batch=8,device='0',workers=0,rect=rect,
                              half=False,conf=0.001,iou=0.7,max_det=300,plots=False,save_json=True,
                              project=str(ROOT/'runs/round4-a'),name=f'{name}-rect{rect}',exist_ok=False)
            prediction=metrics.save_dir/'predictions.json'
            raw=prediction.read_bytes() if prediction.exists() else b'[]'
            (out/f'predictions-rect{rect}.json.gz').write_bytes(gzip.compress(raw,mtime=0))
            values={k:float(v) for k,v in metrics.results_dict.items()}
            evaluations.append({'rect':rect,'metrics':values,'prediction_sha256':hashlib.sha256(raw).hexdigest(),
                                'per_class':[{'class_id':int(c),'AP50':float(ap[0]),'AP50_95':float(ap.mean())}
                                             for c,ap in zip(metrics.box.ap_class_index,metrics.box.all_ap)],
                                'passed':values['metrics/mAP50(B)']>=.95 and values['metrics/mAP50-95(B)']>=.70})
    rows=list(csv.DictReader((out/'results.csv').open()))
    record.update(status='completed',finished_at=now(),counts=counts,evaluations=evaluations,
                  sample_order_sha256=order_hash.hexdigest(),epochs_completed=trainer.epoch+1,
                  checkpoint=str(trainer.last.relative_to(ROOT)),checkpoint_sha256=sha(trainer.last),
                  trace_sha256=sha(out/'assignments.jsonl.gz'),
                  first_loss={k:float(rows[0][k]) for k in ('train/box_loss','train/cls_loss','train/dfl_loss')},
                  last_loss={k:float(rows[-1][k]) for k in ('train/box_loss','train/cls_loss','train/dfl_loss')})
    write_json(out/'run.json',record)
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--imgsz',type=int,required=True)
    a=p.parse_args();main(a.seed,a.imgsz)
