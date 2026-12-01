"""Post-hoc BN-buffer-only calibration probe on the eight memorized images."""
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
from experiment_utils import ROOT,now,sha,write_json

OUT=ROOT/'artifacts/round3/overfit-bn'


def parameter_hash(model):
    h=hashlib.sha256()
    for name,value in model.named_parameters():
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    checkpoint=ROOT/'runs/round3-overfit/scratch8/weights/last.pt'
    original=json.loads((ROOT/'artifacts/round3/overfit/run.json').read_text())
    assert sha(checkpoint)==original['checkpoint_sha256']
    config=ROOT/'data/round3-overfit/dataset.yaml'
    args=get_cfg(overrides=yaml.safe_load((ROOT/'artifacts/round3/overfit/args.yaml').read_text()))
    data=check_det_dataset(str(config))
    dataset=build_yolo_dataset(args,data['train'],8,data,mode='train',rect=False,stride=32)
    batch=torch.stack([dataset[i]['img'] for i in range(len(dataset))]).to('cuda').float()/255
    model=YOLO(str(checkpoint));net=model.model.to('cuda').float().eval()
    before=parameter_hash(net)
    layers=[(n,m) for n,m in net.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    prior={n:(m.running_mean.clone(),m.running_var.clone(),m.momentum) for n,m in layers}
    for n,m in layers:
        m.reset_running_stats();m.momentum=None;m.train()
    started=now()
    with torch.inference_mode():
        for _ in range(10):net(batch)
    changes=[]
    for n,m in layers:
        mean,var,momentum=prior[n]
        changes.append({'name':n,'mean_abs_change':float((m.running_mean-mean).abs().mean()),
                        'variance_abs_change':float((m.running_var-var).abs().mean()),
                        'batches_tracked':int(m.num_batches_tracked)})
        m.momentum=momentum
    net.eval();after=parameter_hash(net);assert before==after
    metrics=model.val(data=str(config),imgsz=320,batch=8,rect=False,half=False,device='0',workers=0,
                      conf=0.001,iou=0.7,max_det=300,plots=False,save_json=True,
                      project=str(ROOT/'runs/round3-overfit'),name='bn-reestimated',exist_ok=False)
    raw=(metrics.save_dir/'predictions.json').read_bytes()
    (OUT/'predictions.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    result={'started_at':started,'finished_at':now(),'checkpoint_sha256':sha(checkpoint),
            'script_sha256':sha(__file__),'parameter_hash_before':before,'parameter_hash_after':after,
            'calibration_steps':10,'calibration_images':8,'batchnorm_layers':len(layers),'buffers':changes,
            'metrics':{k:float(v) for k,v in metrics.results_dict.items()},
            'per_class':{str(int(i)):float(ap) for i,ap in zip(metrics.box.ap_class_index,metrics.box.ap50)},
            'prediction_sha256':hashlib.sha256(raw).hexdigest(),
            'scope':'post-hoc same-training-image BN sensitivity; no parameter updates; no generalization claim'}
    write_json(OUT/'results.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='buffers'},indent=2))


if __name__=='__main__':main()
