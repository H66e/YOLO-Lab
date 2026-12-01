"""Inspect final-checkpoint target assignment without changing the assigner."""
import json
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.loss import v8DetectionLoss
from experiment_utils import ROOT,now,sha,write_json

OUT=ROOT/'artifacts/round3/overfit-assignment'


def main():
    OUT.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    checkpoint=ROOT/'runs/round3-overfit/scratch8/weights/last.pt'
    original=json.loads((ROOT/'artifacts/round3/overfit/run.json').read_text())
    assert sha(checkpoint)==original['checkpoint_sha256']
    config=ROOT/'data/round3-overfit/dataset.yaml'
    args=get_cfg(overrides=yaml.safe_load((ROOT/'artifacts/round3/overfit/args.yaml').read_text()))
    data=check_det_dataset(str(config))
    dataset=build_yolo_dataset(args,data['train'],8,data,mode='train',rect=False,stride=32)
    batch=dataset.collate_fn([dataset[i] for i in range(len(dataset))])
    batch={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
    batch['img']=batch['img'].float()/255
    results=[]
    for mode in ['eval','train']:
        net=YOLO(str(checkpoint)).model.cuda().float();net.args=args;net.train(mode=='train')
        criterion=v8DetectionLoss(net)
        record={'mode':mode,'ground_truth':[]}
        def capture(module,inputs,outputs):
            scores,boxes,anchors,labels,gt,mask=inputs
            target_labels,target_boxes,target_scores,fg,indices=outputs
            inside=module.select_candidates_in_gts(anchors,gt).bool()
            for b in range(len(dataset)):
                for j in range(gt.shape[1]):
                    if not mask[b,j,0]:continue
                    cls=int(labels[b,j,0]);chosen=fg[b]&(indices[b]==j)
                    record['ground_truth'].append({'image':Path(batch['im_file'][b]).name,'class_id':cls,
                        'class_name':data['names'][cls],'width_px':float(gt[b,j,2]-gt[b,j,0]),
                        'height_px':float(gt[b,j,3]-gt[b,j,1]),'candidate_anchors':int(inside[b,j].sum()),
                        'assigned_anchors':int(chosen.sum()),'target_weight':float(target_scores[b,chosen].sum()),
                        'max_class_score':float(scores[b,:,cls].max())})
        hook=criterion.assigner.register_forward_hook(capture)
        with torch.inference_mode():
            _,loss=criterion(net(batch['img']),batch)
        hook.remove();record['loss_box_cls_dfl']=loss.cpu().tolist();results.append(record)
    write_json(OUT/'results.json',{'timestamp':now(),'script_sha256':sha(__file__),
        'checkpoint_sha256':sha(checkpoint),'modes':results,
        'scope':'post-hoc final-checkpoint assignment snapshot; not a history of training assignments or a causal experiment'})
    for r in results:
        print(r['mode'],r['loss_box_cls_dfl'])
        print(json.dumps([g for g in r['ground_truth'] if g['target_weight']<1e-6],indent=2))


if __name__=='__main__':main()
