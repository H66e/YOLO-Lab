"""Dev-only choice of a measured inference configuration, followed by report evaluation."""
import argparse
import gc
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.modules import block
from experiment_utils import ROOT, OUT, evaluate, write_json, sha, now
sys.path.insert(0,str(ROOT))
from lab.attention import attention_backend


def cached_eval(candidate,split,refresh=False):
    name='opt_'+candidate['name']+'_'+split
    return evaluate(ROOT/'weights/yolov13n.pt',split,name,imgsz=candidate['imgsz'],
                    half=candidate['half'],backend=candidate['backend'],refresh=refresh)


def timed_round(candidate,config):
    gc.collect()
    torch.cuda.empty_cache()
    network=YOLO(str(ROOT/'weights/yolov13n.pt')).model.float().eval().fuse(verbose=False).cuda()
    dtype=torch.float16 if candidate['half'] else torch.float32
    network=network.to(dtype=dtype)
    generator=torch.Generator().manual_seed(42)
    x=torch.rand(1,3,candidate['imgsz'],candidate['imgsz'],generator=generator).cuda().to(dtype)
    with attention_backend(candidate['backend']), torch.inference_mode():
        for _ in range(config['warmup_iterations']):
            network(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_bytes=torch.cuda.memory_allocated()
        samples=[]
        for _ in range(config['iterations_per_round']):
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            network(x)
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns()-start)/1e6)
        peak=torch.cuda.max_memory_allocated()
    del network,x
    return {'milliseconds':samples,'median_ms':statistics.median(samples),
            'p95_ms':float(np.percentile(samples,95)),
            'peak_allocated_bytes':peak,'baseline_allocated_bytes':base_bytes,
            'transient_peak_bytes':peak-base_bytes}


def main(refresh=False):
    torch.set_num_threads(4)
    assert not block.USE_FLASH_ATTN, 'manual baseline requires the pinned explicit-attention path'
    config=json.loads((ROOT/'configs/stage34.json').read_text())['optimization']
    candidates=config['candidates']
    env={'captured_at':now(),'python':platform.python_version(),'torch':torch.__version__,
         'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'cpu_threads':torch.get_num_threads(),
         'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
         'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
         'upstream_commit':subprocess.check_output(['git','-C',str(ROOT/'third_party/yolov13'),'rev-parse','HEAD'],text=True).strip(),
         'source_sha256':{'lab/attention.py':sha(ROOT/'lab/attention.py'),
                          'scripts/run_optimization.py':sha(__file__),
                          'configs/stage34.json':sha(ROOT/'configs/stage34.json')}}
    write_json(OUT/'optimization-environment.json',env)
    development={c['name']:cached_eval(c,'dev',refresh)['coco']['AP'] for c in candidates}
    timing_path=OUT/'timing.json'
    rounds=[]
    rng=random.Random(config['round_order_seed'])
    for i in range(config['rounds']):
        order=list(candidates)
        rng.shuffle(order)
        for c in order:
            result={'round':i,'candidate':c['name'],**timed_round(c,config)}
            rounds.append(result)
            write_json(timing_path,{'scope':config['latency_scope'],'batch':1,'warmup':config['warmup_iterations'],'results':rounds})
            print(f"round={i} {c['name']} median={result['median_ms']:.3f} ms",flush=True)
    summary={}
    for c in candidates:
        rows=[r for r in rounds if r['candidate']==c['name']]
        samples=[v for r in rows for v in r['milliseconds']]
        summary[c['name']]={'dev_AP':development[c['name']], 'median_ms':statistics.median(samples),
                            'p95_ms':float(np.percentile(samples,95)),
                            'round_median_ms':[r['median_ms'] for r in rows],
                            'max_peak_allocated_bytes':max(r['peak_allocated_bytes'] for r in rows)}
    baseline=summary['manual_fp32_640']
    eligible=[]
    for name,row in summary.items():
        row['dev_AP_drop_pp']=100*(baseline['dev_AP']-row['dev_AP'])
        row['latency_reduction_percent']=100*(1-row['median_ms']/baseline['median_ms'])
        row['eligible']=row['dev_AP_drop_pp']<=0.2 and row['latency_reduction_percent']>=5.0
        if row['eligible']:
            eligible.append(name)
    selected=min(eligible,key=lambda n:summary[n]['median_ms']) if eligible else 'manual_fp32_640'
    decision={'selected_at':now(),'selected':selected,'report_set_used_for_selection':False,
              'report_metrics_preexisting':any((OUT/'evaluations'/('opt_'+c['name']+'_report')/'metrics.json').exists() for c in candidates),
              'criteria':config['selection'],'development_and_timing':summary}
    write_json(OUT/'optimization-selection.json',decision)
    # Evaluate every preregistered condition for transparent trade-off reporting, without reselection.
    for c in candidates:
        cached_eval(c,'report',refresh)
    print('Optimization selected from development evidence:',selected,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--refresh-cache",action="store_true")
    main(parser.parse_args().refresh_cache)
