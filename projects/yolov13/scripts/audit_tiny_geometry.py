"""CPU pixel-level check of the registered train/validation geometries, without model forwards."""
import json
import yaml
import torch
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from experiment_utils import ROOT,now,sha,write_json
from probe_overfit_preprocessing import tensor_records
from evaluation_identity import clear_loader_caches


def tiny_config():
    manifest=json.loads((ROOT/'artifacts/round3/overfit/data-manifest.json').read_text())['images']
    for item in manifest:
        assert sha(ROOT/item['path'])==item['sha256'] and sha(ROOT/item['label_path'])==item['label_sha256']
    folder=ROOT/'data/round4-a';folder.mkdir(exist_ok=True)
    listing=folder/'tiny.txt';listing.write_text(''.join(str(ROOT/item['path'])+'\n' for item in manifest))
    names=yaml.safe_load((ROOT/'third_party/yolov13/ultralytics/cfg/datasets/coco.yaml').read_text())['names']
    config=folder/'tiny.yaml'
    write_json(config,{'path':str(ROOT/'data'),'train':str(listing),'val':str(listing),'names':names})
    clear_loader_caches(config,'val')
    return config


@lru_cache(maxsize=4)
def native_targets(size,rect):
    """Mirror effective validation label geometry, including resize rounding and clipping."""
    args=get_cfg(overrides=yaml.safe_load((ROOT/f'artifacts/round4-a/training/seed42-{size}/args.yaml').read_text()))
    args.rect=rect
    data=check_det_dataset(str(tiny_config()))
    dataset=build_yolo_dataset(args,data['val'],8,data,mode='val',rect=rect,stride=32)
    batch=dataset.collate_fn([dataset[i] for i in range(len(dataset))])
    validator=SimpleNamespace(device=torch.device('cpu'))
    return {int(Path(path).stem):DetectionValidator._prepare_batch(validator,i,batch)
            for i,path in enumerate(batch['im_file'])}


def main():
    torch.set_num_threads(2)
    data=check_det_dataset(str(tiny_config()))
    rows=[]
    for size in (320,640):
        path=ROOT/f'artifacts/round4-a/training/seed42-{size}/args.yaml'
        args=get_cfg(overrides=yaml.safe_load(path.read_text()))
        training=build_yolo_dataset(args,data['train'],8,data,mode='train',rect=False,stride=32)
        train_records=tensor_records(training)
        assert train_records==tensor_records(training)
        for rect in (True,False):
            args.rect=rect
            validation=build_yolo_dataset(args,data['val'],8,data,mode='val',rect=rect,stride=32)
            records=tensor_records(validation)
            rows.append({'imgsz':size,'rect':rect,'training_inputs':train_records,'validation_inputs':records,
                         'pixels_match_training':records==train_records,'training_args_sha256':sha(path)})
    targets={f'{size}-rect{rect}':{str(k):{'class_ids':v['cls'].tolist(),'xyxy':v['bbox'].tolist()}
                                  for k,v in native_targets(size,rect).items()}
             for size in (320,640) for rect in (True,False)}
    result={'created_at':now(),'script_sha256':sha(__file__),'results':rows,'native_validation_labels':targets,
            'scope':'CPU dataset transforms only, no additional training or inference; pixel equality alone does not prove all causes of metric differences'}
    write_json(ROOT/'artifacts/round4-a/geometry.json',result)
    print(json.dumps([{k:v for k,v in r.items() if k not in ('training_inputs','validation_inputs')} for r in rows],indent=2))


if __name__=='__main__':main()
