"""Evaluate dev first; freeze the training choice before inspecting report results."""
import json
import statistics
import torch
from experiment_utils import ROOT, OUT, evaluate, write_json, now, sha

if __name__=='__main__':
    torch.set_num_threads(4)
    config=json.loads((ROOT/'configs/stage34.json').read_text())
    followup=json.loads((ROOT/'configs/stage34-followup.json').read_text())
    variants=config['variants']+list(followup['variants'])
    def cached(checkpoint,split,name):
        path=OUT/'evaluations'/name/'metrics.json'
        if path.exists():
            result=json.loads(path.read_text())
            assert result['checkpoint_sha256']==sha(checkpoint), 'Cached metrics do not match checkpoint'
            return result
        return evaluate(checkpoint,split,name)
    official=ROOT/'weights/yolov13n.pt'
    baseline=cached(official,'dev','official_dev320')
    scores={}
    for variant in variants:
        scores[variant]=[]
        for seed in config['seeds']:
            name=f'{variant}_seed{seed}'
            run=json.loads((OUT/'training'/name/'run.json').read_text())
            assert run['status']=='completed'
            result=cached(ROOT/run['best_checkpoint'],'dev',name+'_dev320')
            scores[variant].append(result['coco']['AP'])
    means={k:statistics.mean(v) for k,v in scores.items()}
    choices={**means,'official_unmodified':baseline['coco']['AP']}
    decision={'recorded_at':now(),'development_ap':scores,'development_mean_ap':choices,
              'selected':max(choices,key=choices.get),'criterion':'highest mean development COCO AP; official unchanged is an eligible choice',
              'report_set_used_for_selection':False}
    write_json(OUT/'training-selection.json',decision)
    print('Training selection frozen:',decision['selected'],flush=True)
    cached(official,'report','official_report320')
    for variant in variants:
        for seed in config['seeds']:
            name=f'{variant}_seed{seed}'
            run=json.loads((OUT/'training'/name/'run.json').read_text())
            cached(ROOT/run['best_checkpoint'],'report',name+'_report320')
    print('All development and report evaluations complete.',flush=True)
