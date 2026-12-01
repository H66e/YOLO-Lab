"""Small local-data training throughput probe; not an accuracy or full-dataset experiment."""
import gc
import argparse
import json
import shutil
import sys
import time
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.torch_utils import init_seeds
from experiment_utils import ROOT,now,sha,write_json,verify_data
from evaluation_identity import runtime_identity,implementation_identity
sys.path.insert(0,str(ROOT))
from lab.trainer import seeded_loader
from lab.attention import attention_backend


def probe(batch,config,init_scale):
    init_seeds(42,deterministic=True)
    model=YOLO('yolov13n.yaml').model.cuda().float().train()
    args=get_cfg(overrides={'data':str(ROOT/'data/stage34/dataset.yaml'),'imgsz':config['imgsz'],
                           'batch':batch,'workers':2,'cache':False,'rect':False,
                           'mosaic':1.,'mixup':0.,'copy_paste':.1,'scale':.5})
    data=check_det_dataset(args.data)
    dataset=build_yolo_dataset(args,data['train'],batch,data,mode='train',rect=False,stride=32)
    loader=seeded_loader(dataset,batch,2,True,42)
    iterator=iter(loader)
    model.args=args
    optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.937,weight_decay=.0005,nesterov=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=init_scale)
    samples=[]
    with attention_backend('manual'):
        for step in range(config['warmup']+config['measured_steps']):
            if step==config['warmup']:torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize();start=time.perf_counter_ns()
            try:item=next(iterator)
            except StopIteration:
                iterator=iter(loader);item=next(iterator)
            loaded=time.perf_counter_ns()
            item={k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in item.items()}
            item['img']=item['img'].float()/255
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.float16):
                loss,components=model(item)
            scale=scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            scaler.step(optimizer);scaler.update()
            torch.cuda.synchronize();end=time.perf_counter_ns()
            assert torch.isfinite(components).all(), 'Non-finite loss invalidates capacity probe'
            if step>=config['warmup']:
                samples.append({'step':step,'total_ms':(end-start)/1e6,'data_wait_ms':(loaded-start)/1e6,
                                'loss':components.detach().cpu().tolist(),
                                'scale_before':scale,'scale_after':scaler.get_scale(),
                                'optimizer_update_skipped':scaler.get_scale()<scale})
    seconds=sum(s['total_ms'] for s in samples)/1000
    throughput=batch*len(samples)/seconds
    result={'microbatch':batch,'samples':samples,'images_per_second':throughput,
            'step_median_ms':float(np.median([s['total_ms'] for s in samples])),
            'step_p95_ms':float(np.percentile([s['total_ms'] for s in samples],95)),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'measured_updates_skipped':sum(s['optimizer_update_skipped'] for s in samples),
            'conditional_600epoch_hours':config['full_dataset_images']*config['full_epochs']/throughput/3600,
            'effective_config':vars(args)}
    del iterator,loader,model,optimizer,scaler,item,loss,components
    gc.collect();torch.cuda.empty_cache()
    return result


def main(init_scale=65536.,name='capacity'):
    assert name in ('capacity','capacity-scale1024')
    out=ROOT/'artifacts/round4-a'/name;out.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'configs/round4-a.json').read_text())['training_capacity']
    verify_data()
    torch.set_num_threads(4)
    record={'started_at':now(),'config':config,'init_scale':init_scale,'runtime':runtime_identity(),
            'implementation':implementation_identity([__file__,ROOT/'lab/trainer.py']),
            'dataset_manifest_sha256':sha(ROOT/'artifacts/stage34/data-manifest.json'),
            'scope':'128 local COCO128 images, two loader workers, warmed file cache; SGD update every microbatch, FP16 AMP, manual attention',
            'limitations':['not full COCO or a convergence experiment','no EMA, validation, checkpoint writes or distributed communication in timed steps',
                           'no accumulation; a different effective batch changes update cost and optimization',
                           'uniform optimizer weight decay for this capacity probe, not the official grouped training recipe',
                           'thermal and shared-machine conditions can vary over long runs']}
    record['results']=[probe(b,config,init_scale) for b in config['microbatches']]
    disk=shutil.disk_usage(ROOT)
    record['disk']={'total':disk.total,'used':disk.used,'free':disk.free,
                    'existing_paths':{str(p.relative_to(ROOT)):sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
                                      if p.is_dir() else p.stat().st_size
                                      for p in (ROOT/'data').iterdir()}}
    record['finished_at']=now();write_json(out/'results.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='results'},indent=2))
    for r in record['results']:print(json.dumps({k:v for k,v in r.items() if k not in ('samples','effective_config')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--init-scale',type=float,default=65536.)
    parser.add_argument('--name',default='capacity')
    args=parser.parse_args();main(args.init_scale,args.name)
