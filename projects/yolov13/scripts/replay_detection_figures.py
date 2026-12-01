"""Recreate the four fixed COCO detection examples, without changing archived images."""
import json
import sys
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from experiment_utils import ROOT,now,sha,write_json
sys.path.insert(0,str(ROOT))
from lab.attention import attention_backend


def main():
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    weights=ROOT/'weights/yolov13n.pt'
    assert sha(weights)=='6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7'
    selected=json.loads((ROOT/'artifacts/data-manifest.json').read_text())['images'][:4]
    sources=[ROOT/'data/coco/images/val2017'/item['file_name'] for item in selected]
    for path,item in zip(sources,selected):assert sha(path)==item['sha256']
    out=ROOT/'runs/round4-a/figure-audit/photos';out.mkdir(exist_ok=True)
    with attention_backend('manual'):
        results=YOLO(str(weights)).predict([str(p) for p in sources],imgsz=640,conf=.25,iou=.7,device='0',verbose=False)
    rows=[]
    for result,item in zip(results,selected):
        rebuilt=out/item['file_name'];original=ROOT/'artifacts/figures'/item['file_name']
        result.save(filename=str(rebuilt))
        a=np.array(Image.open(original).convert('RGB'));b=np.array(Image.open(rebuilt).convert('RGB'))
        equal=a.shape==b.shape and np.array_equal(a,b)
        rows.append({'image':item['file_name'],'source_sha256':item['sha256'],
                     'original_sha256':sha(original),'rebuilt_sha256':sha(rebuilt),
                     'pixels_identical':equal,'detections':len(result.boxes)})
    record={'created_at':now(),'script_sha256':sha(__file__),'weight_sha256':sha(weights),
            'source':'first four fixed manifest images; COCO photos with predicted boxes, labels and scores',
            'images':rows,'all_pixels_identical':all(r['pixels_identical'] for r in rows)}
    write_json(ROOT/'artifacts/round4-a/photo-replay.json',record)
    print(json.dumps(record,indent=2))
    assert record['all_pixels_identical'],'Inspect rendering differences; do not overwrite archived images'


if __name__=='__main__':main()
