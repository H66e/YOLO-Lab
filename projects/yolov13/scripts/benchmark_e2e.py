# SPDX-License-Identifier: AGPL-3.0-only
# Pipeline adapted from the pinned Ultralytics BasePredictor and DetectionPredictor.
"""Serial JPEG-to-CPU detections benchmark, with separately instrumented stage diagnostics."""
import gc
import gzip
import hashlib
import json
import random
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import ops
from experiment_utils import ROOT,now,sha,write_json
from evaluation_identity import runtime_identity,implementation_identity
sys.path.insert(0,str(ROOT))
from lab.attention import attention_backend

OUT=ROOT/'artifacts/round4-a/e2e'


class SquarePredictor(DetectionPredictor):
    """Pinned upstream pre_transform ignores rect=False; enforce the registered geometry."""
    def pre_transform(self,images):
        letterbox=LetterBox(self.imgsz,auto=False,stride=self.model.stride)
        return [letterbox(image=im) for im in images]


def statistics(values):
    return {'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95)),
            'mean_ms':float(np.mean(values)),'serial_images_per_second':1000/float(np.mean(values))}


class Pipeline:
    def __init__(self,weights,config):
        self.net=YOLO(str(weights)).model.float().eval().cuda().fuse(verbose=False)
        self.config=config
        self.letterbox=LetterBox(new_shape=(config['imgsz'],config['imgsz']),auto=False)

    def __call__(self,path,stages=None):
        if stages is not None:
            torch.cuda.synchronize();tick=time.perf_counter_ns()
        def mark(name):
            nonlocal tick
            torch.cuda.synchronize()
            current=time.perf_counter_ns();stages[name]=(current-tick)/1e6;tick=current
        original=cv2.imread(str(path))
        if original is None:raise ValueError(path)
        if stages is not None:mark('read_decode')
        image=self.letterbox(image=original)
        image=np.ascontiguousarray(image[None,:,:,::-1].transpose(0,3,1,2))
        tensor=torch.from_numpy(image)
        if stages is not None:mark('cpu_preprocess')
        tensor=tensor.cuda().float()
        tensor/=255
        if stages is not None:mark('h2d_normalize')
        prediction=self.net(tensor)
        if stages is not None:mark('network_decode')
        boxes=ops.non_max_suppression(prediction,self.config['conf'],self.config['iou'],
                                      agnostic=False,max_det=self.config['max_det'])[0]
        boxes[:,:4]=ops.scale_boxes(tensor.shape[2:],boxes[:,:4],original.shape)
        if stages is not None:mark('nms_scale')
        result=boxes.detach().cpu().numpy()
        if stages is not None:mark('d2h')
        return result


def telemetry():
    return subprocess.check_output(['nvidia-smi',
        '--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used',
        '--format=csv,noheader'],text=True).strip()


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'configs/round4-a.json').read_text())['e2e']
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=True
    weights=ROOT/config['weights']
    assert sha(weights)=='6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7'
    manifest=json.loads((ROOT/'artifacts/data-manifest.json').read_text())
    images=manifest['images'];assert len(images)==config['images']
    paths=[ROOT/'data/coco/images/val2017'/i['file_name'] for i in images]
    # Reading every file also makes the explicitly warm OS file-cache condition concrete.
    for path,item in zip(paths,images):assert sha(path)==item['sha256']
    record={'started_at':now(),'config':config,'weight_sha256':sha(weights),
            'manifest_sha256':sha(ROOT/'artifacts/data-manifest.json'),
            'image_ids':[i['id'] for i in images],
            'implementation':implementation_identity([__file__]),'runtime':runtime_identity(),
            'quality_reference':'YOLO.predict with SquarePredictor overriding only pre_transform to enforce auto=False; pinned upstream ignores rect=False there',
            'boundary':'resident model, warm OS cache, JPEG path to CPU Nx6 array; no rendering, Results wrappers, API dispatch or saving'}
    pipeline=Pipeline(weights,config)
    quality=[]
    with torch.inference_mode():
        for backend in config['backends']:
            reference=YOLO(str(weights))
            with attention_backend(backend):
                for path in paths:
                    expected=reference.predict(str(path),predictor=SquarePredictor,imgsz=config['imgsz'],batch=1,device='0',
                                               half=False,rect=False,conf=config['conf'],iou=config['iou'],
                                               max_det=config['max_det'],save=False,verbose=False)[0].boxes.data.cpu().numpy()
                    actual=pipeline(path)
                    assert actual.shape==expected.shape,(backend,path,actual.shape,expected.shape)
                    np.testing.assert_allclose(actual[:,:4],expected[:,:4],rtol=1e-5,atol=1e-3)
                    np.testing.assert_allclose(actual[:,4],expected[:,4],rtol=1e-5,atol=1e-5)
                    np.testing.assert_array_equal(actual[:,5],expected[:,5])
                    quality.append({'backend':backend,'image':path.name,'detections':len(actual),
                                    'max_box_error':float(np.abs(actual[:,:4]-expected[:,:4]).max(initial=0)),
                                    'max_score_error':float(np.abs(actual[:,4]-expected[:,4]).max(initial=0)),
                                    'pipeline_sha256':hashlib.sha256(actual.tobytes()).hexdigest(),
                                    'reference_sha256':hashlib.sha256(expected.tobytes()).hexdigest()})
            del reference
        gc.collect();torch.cuda.empty_cache()
        write_json(OUT/'quality.json',{'comparisons':quality,'all_passed':True,'images_per_backend':len(paths),
                                     'box_atol':.001,'box_rtol':1e-5,'score_atol':1e-5,'score_rtol':1e-5})
        rng=random.Random(config['order_seed'])
        rounds=[]
        for round_id in range(config['rounds']):
            order=list(config['backends']);rng.shuffle(order)
            indices=list(range(len(paths)));rng.shuffle(indices)
            for backend in order:
                before=telemetry()
                with attention_backend(backend):
                    for i in range(config['warmup']):pipeline(paths[indices[i%len(paths)]])
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    samples=[]
                    for i in indices:
                        torch.cuda.synchronize();start=time.perf_counter_ns()
                        pipeline(paths[i])
                        torch.cuda.synchronize();samples.append((time.perf_counter_ns()-start)/1e6)
                    peak=torch.cuda.max_memory_allocated()
                row={'round':round_id,'backend':backend,'backend_order':order,'image_indices':indices,
                     'milliseconds':samples,**statistics(samples),'peak_allocated_bytes':peak,
                     'telemetry_before':before,'telemetry_after':telemetry()}
                rounds.append(row);write_json(OUT/'timing.json',{'rounds':rounds})
                print(f'round {round_id} {backend}: {row["median_ms"]:.4f} ms',flush=True)
        stages=[]
        for backend in config['backends']:
            with attention_backend(backend):
                for i in range(config['warmup']):pipeline(paths[i])
                for path in paths:
                    row={};pipeline(path,row)
                    stages.append({'backend':backend,'image':path.name,'milliseconds':row})
        write_json(OUT/'stages.json',{'samples':stages,'scope':'separate pass; per-stage CUDA synchronization perturbs scheduling'})
    summary={b:statistics([v for r in rounds if r['backend']==b for v in r['milliseconds']]) for b in config['backends']}
    reductions=[]
    for i in range(config['rounds']):
        paired={r['backend']:r['median_ms'] for r in rounds if r['round']==i}
        reductions.append(100*(1-paired['sdpa']/paired['manual']))
    record.update(finished_at=now(),summary=summary,paired_round_reduction_percent=reductions,
                  median_paired_reduction_percent=float(np.median(reductions)),
                  consistent_reduction=bool(all(v>0 for v in reductions) and np.median(reductions)>=5),
                  stage_summary={b:{s:statistics([r['milliseconds'][s] for r in stages if r['backend']==b])
                                    for s in stages[0]['milliseconds']} for b in config['backends']})
    write_json(OUT/'summary.json',record)
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
