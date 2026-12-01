"""CPU pixel-level check of the registered train/validation geometries, without model forwards."""
import json
import yaml
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from experiment_utils import ROOT,now,sha,write_json
from probe_overfit_preprocessing import tensor_records


def main():
    torch.set_num_threads(2)
    data=check_det_dataset(str(ROOT/'data/round4-a/tiny.yaml'))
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
    result={'created_at':now(),'script_sha256':sha(__file__),'results':rows,
            'scope':'CPU dataset transforms only, no additional training or inference; pixel equality alone does not prove all causes of metric differences'}
    write_json(ROOT/'artifacts/round4-a/geometry.json',result)
    print(json.dumps([{k:v for k,v in r.items() if k not in ('training_inputs','validation_inputs')} for r in rows],indent=2))


if __name__=='__main__':main()
