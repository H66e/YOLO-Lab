"""CPU-only replay of saved predictions, pairing checks and descriptive plots."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class,box_iou
from experiment_utils import ROOT,now,sha,write_json
from audit_tiny_geometry import native_targets

OUT=ROOT/'artifacts/round4-a'


def replay(predictions,manifest,size,rect):
    """Rebuild matching from transformed original labels and saved, rounded pixel boxes."""
    tp,confidence,classes,targets=[],[],[],[]
    matcher=SimpleNamespace(iouv=torch.linspace(.5,.95,10))
    # Preserve saved prediction order, including ties; empty images only add GT counts.
    by_id={item['id']:item for item in manifest}
    order=list(dict.fromkeys(p['image_id'] for p in predictions))
    order.extend(i for i in by_id if i not in order)
    ordered=[by_id[i] for i in order]
    transformed=native_targets(size,rect)
    for item in ordered:
        target=transformed[item['id']]['cls']
        boxes=transformed[item['id']]['bbox']
        rows=[p for p in predictions if p['image_id']==item['id']]
        predicted=torch.tensor([[*p['bbox'],p['score'],p['category_id']-1] for p in rows],dtype=torch.float32).reshape(-1,6)
        predicted[:,2:4]+=predicted[:,:2]
        correct=BaseValidator.match_predictions(matcher,predicted[:,5],target,box_iou(boxes,predicted[:,:4]))
        tp.append(correct.numpy());confidence.extend(predicted[:,4].tolist());classes.extend(predicted[:,5].tolist());targets.extend(target.tolist())
    result=ap_per_class(np.concatenate(tp),np.array(confidence),np.array(classes),np.array(targets))
    ap=result[5]
    return {'AP50':float(ap[:,0].mean()),'AP50_95':float(ap.mean()),
            'per_class':[{'class_id':int(c),'AP50':float(a[0]),'AP50_95':float(a.mean())} for c,a in zip(result[6],ap)]}


def main():
    torch.set_num_threads(2)
    manifest_path=ROOT/'artifacts/round3/overfit/data-manifest.json'
    manifest=json.loads(manifest_path.read_text())['images']
    for item in manifest:
        assert sha(ROOT/item['path'])==item['sha256'] and sha(ROOT/item['label_path'])==item['label_sha256']
    protocol=json.loads((ROOT/'configs/round4-a.json').read_text())
    records=[];trajectories={};audits=[]
    for seed in protocol['diagnostic']['seeds']:
        for size in protocol['diagnostic']['imgsz']:
            name=f'seed{seed}-{size}';folder=OUT/'training'/name
            record=json.loads((folder/'run.json').read_text())
            assert record['status']=='completed' and record['counts']=={'forwards':1000,'objects':22000,'updates':1000}
            assert record['manifest_sha256']==sha(manifest_path)
            assert record['protocol_sha256']==sha(ROOT/'configs/round4-a.json')
            assert record['script_sha256']==sha(ROOT/'scripts/trace_tiny_training.py')
            assert record['trace_sha256']==sha(folder/'assignments.jsonl.gz')
            if (ROOT/record['checkpoint']).exists():assert record['checkpoint_sha256']==sha(ROOT/record['checkpoint'])
            trace=[json.loads(line) for line in gzip.open(folder/'assignments.jsonl.gz','rt')]
            assert len(trace)==1000
            orders=hashlib.sha256();by_object={}
            for step,row in enumerate(trace,1):
                assert row['step']==step and row['prior_updates']==step-1 and len(row['objects'])==22
                orders.update(json.dumps(row['sample_order']).encode())
                keys=set()
                for obj in row['objects']:
                    key=obj['image']+':'+str(obj['gt_index']);keys.add(key)
                    assert 0<=obj['assigned_anchors']<=obj['candidate_anchors']
                    assert obj['target_weight']>=0 and np.isfinite(obj['target_weight'])
                    by_object.setdefault(key,[]).append(obj)
                assert len(keys)==22
            assert orders.hexdigest()==record['sample_order_sha256']
            assert len(by_object)==22 and all(len(v)==1000 for v in by_object.values())
            trajectories[name]=by_object
            object_summary=[]
            for key,rows in by_object.items():
                assert len({r['class_id'] for r in rows})==1
                weights=np.array([r['target_weight'] for r in rows])
                reached=np.flatnonzero(weights>=1.)
                object_summary.append({'object':key,'class_id':rows[0]['class_id'],
                                       'width_px':rows[0]['width_px'],'height_px':rows[0]['height_px'],
                                       'first_weight':float(weights[0]),'last_weight':float(weights[-1]),
                                       'first100_median_weight':float(np.median(weights[:100])),
                                       'last100_median_weight':float(np.median(weights[-100:])),
                                       'zero_assignment_steps':sum(r['assigned_anchors']==0 for r in rows),
                                       'first_step_weight_ge1':int(reached[0]+1) if len(reached) else None,
                                       'last_assigned':rows[-1]['assigned_anchors'],
                                       'last_class_score':rows[-1]['max_class_score']})
            for evaluation in record['evaluations']:
                raw=gzip.decompress((folder/f'predictions-rect{evaluation["rect"]}.json.gz').read_bytes())
                assert hashlib.sha256(raw).hexdigest()==evaluation['prediction_sha256']
                recomputed=replay(json.loads(raw),manifest,size,evaluation['rect'])
                differences={'AP50':abs(recomputed['AP50']-evaluation['metrics']['metrics/mAP50(B)']),
                             'AP50_95':abs(recomputed['AP50_95']-evaluation['metrics']['metrics/mAP50-95(B)'])}
                # JSON boxes have 3 decimals and scores 5; record actual residual, never rewrite metrics.
                assert max(differences.values())<1e-5,(name,evaluation['rect'],differences)
                np.testing.assert_allclose([[r['AP50'],r['AP50_95']] for r in recomputed['per_class']],
                                            [[r['AP50'],r['AP50_95']] for r in evaluation['per_class']],atol=1e-5,rtol=0)
                audits.append({'run':name,'rect':evaluation['rect'],'recomputed':recomputed,'absolute_residual':differences})
            records.append({'name':name,'seed':seed,'imgsz':size,'training_seconds':record['training_call_seconds'],
                            'initial_state_sha256':record['initial_state_sha256'],'sample_order_sha256':record['sample_order_sha256'],
                            'checkpoint_sha256':record['checkpoint_sha256'],'evaluations':record['evaluations'],
                            'objects':object_summary})
    for seed in protocol['diagnostic']['seeds']:
        pair=[r for r in records if r['seed']==seed]
        assert pair[0]['initial_state_sha256']==pair[1]['initial_state_sha256']
        assert pair[0]['sample_order_sha256']==pair[1]['sample_order_sha256']
    old=json.loads((ROOT/'artifacts/round3/overfit/run.json').read_text())
    first=records[0]
    assert first['initial_state_sha256']==old['initial_state_sha256']
    assert first['evaluations'][0]['prediction_sha256']==old['prediction_sha256']
    old_rows=list(csv.DictReader((ROOT/'artifacts/round3/overfit/results.csv').open()))
    new_rows=list(csv.DictReader((OUT/'training/seed42-320/results.csv').open()))
    columns=['train/box_loss','train/cls_loss','train/dfl_loss','metrics/mAP50(B)','metrics/mAP50-95(B)']
    assert len(old_rows)==len(new_rows)==1000
    assert all(a[k]==b[k] for a,b in zip(old_rows,new_rows) for k in columns)
    aggregates={}
    for size in protocol['diagnostic']['imgsz']:
        rows=[r for r in records if r['imgsz']==size]
        aggregates[str(size)]={}
        for rect in (True,False):
            evaluations=[next(e for e in r['evaluations'] if e['rect']==rect) for r in rows]
            aggregates[str(size)][str(rect)]={metric:{'mean':float(np.mean([e['metrics'][metric] for e in evaluations])),
                'sample_std':float(np.std([e['metrics'][metric] for e in evaluations],ddof=1))} for metric in ('metrics/mAP50(B)','metrics/mAP50-95(B)')}
            aggregates[str(size)][str(rect)]['passed']=sum(e['passed'] for e in evaluations)
    summary={'created_at':now(),'runs':records,'aggregate':aggregates,
             'paired_initialization_and_order':True,'seed42_320_exact_old_curve_and_predictions':True,
             'exploratory_weight_threshold':1.,'threshold_scope':'descriptive trajectory summary only, not a registered success test',
             'scope':'same 8 images and 22 GT; raw training-model assignments before updates; final evaluation uses upstream EMA last.pt'}
    write_json(OUT/'training-summary.json',summary)
    audit={'created_at':now(),'script_sha256':sha(__file__),
           'prediction_replays':audits,'trace_steps_checked':6000,'trace_objects_checked':132000,
           'scope':'saved JSON predictions plus original labels with exact validation resize/letterbox/inverse geometry; uses pinned CPU IoU matching and AP integration, not a second metric implementation'}
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
    for ax,(cls,label) in zip(axes.flat,[(2,'Car'),(24,'Backpack'),(30,'Skis'),(77,'Teddy bear')]):
        for record in records:
            rows=next(rows for rows in trajectories[record['name']].values() if rows[0]['class_id']==cls)
            ax.semilogy(np.arange(1,1001),np.maximum([r['target_weight'] for r in rows],1e-15),
                        color={320:'#2867b2',640:'#d05a24'}[record['imgsz']],
                        linestyle={42:'-',43:'--',44:':'}[record['seed']],linewidth=1,
                        label=f'{record["imgsz"]}, seed {record["seed"]}')
        ax.set_title(label);ax.set_ylabel('Sum of target scores');ax.grid(alpha=.2)
    axes[1,0].set_xlabel('Actual training forward (before update)');axes[1,1].set_xlabel('Actual training forward (before update)')
    axes[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle('Previously missed objects: assignment trajectories (same-image diagnostic)')
    fig.tight_layout();fig.savefig(figures/'assignment-trajectories.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for i,record in enumerate(records):
        primary=record['evaluations'][0]['metrics']
        ax.bar(i-.17,100*primary['metrics/mAP50(B)'],.34,color='#2867b2',label='AP50' if i==0 else None)
        ax.bar(i+.17,100*primary['metrics/mAP50-95(B)'],.34,color='#d05a24',label='AP50:95' if i==0 else None)
    ax.axhline(95,ls='--',color='#2867b2',alpha=.7);ax.axhline(70,ls='--',color='#d05a24',alpha=.7)
    ax.set_xticks(range(6),[r['name'].replace('seed','s') for r in records]);ax.set_ylabel('Same-image AP (%)')
    ax.set_ylim(0,105);ax.set_title('Final EMA checkpoint, rect=True; dashed lines: registered thresholds');ax.legend(loc='lower right')
    fig.tight_layout();fig.savefig(figures/'tiny-final-ap.png',dpi=160);plt.close(fig)
    timing=json.loads((OUT/'e2e/timing.json').read_text())['rounds']
    e2e=json.loads((OUT/'e2e/summary.json').read_text())
    quality=json.loads((OUT/'e2e/quality.json').read_text())
    assert quality['all_passed'] and len(quality['comparisons'])==256
    for round_id in range(5):
        pair=[r for r in timing if r['round']==round_id]
        assert {r['backend'] for r in pair}=={'manual','sdpa'} and len(pair)==2
        assert pair[0]['image_indices']==pair[1]['image_indices'] and len(pair[0]['image_indices'])==128
    for backend in ('manual','sdpa'):
        values=[v for r in timing if r['backend']==backend for v in r['milliseconds']]
        assert len(values)==640 and all(np.isfinite(v) and v>0 for v in values)
        reported=e2e['summary'][backend]
        np.testing.assert_allclose([np.median(values),np.percentile(values,95),np.mean(values),1000/np.mean(values)],
                                   [reported[k] for k in ('median_ms','p95_ms','mean_ms','serial_images_per_second')],rtol=0,atol=1e-12)
    reductions=[100*(1-next(r['median_ms'] for r in timing if r['round']==i and r['backend']=='sdpa')/
                       next(r['median_ms'] for r in timing if r['round']==i and r['backend']=='manual')) for i in range(5)]
    np.testing.assert_allclose(reductions,e2e['paired_round_reduction_percent'],rtol=0,atol=1e-12)
    assert e2e['consistent_reduction']==(all(v>0 for v in reductions) and np.median(reductions)>=5)
    skipped={}
    for name in ('capacity','capacity-scale1024'):
        capacity=json.loads((OUT/name/'results.json').read_text())
        skipped[name]=[]
        for result in capacity['results']:
            assert len(result['samples'])==50
            speed=result['microbatch']*50/(sum(s['total_ms'] for s in result['samples'])/1000)
            np.testing.assert_allclose(speed,result['images_per_second'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(118287*600/speed/3600,result['conditional_600epoch_hours'],rtol=0,atol=1e-12)
            assert result['measured_updates_skipped']==sum(s['optimizer_update_skipped'] for s in result['samples'])
            skipped[name].append(result['measured_updates_skipped'])
    audit.update(all_passed=True,e2e_latency_samples_checked=1280,reference_comparisons=256,
                 capacity_samples_checked=200,capacity_updates_skipped=skipped,e2e_acceptance_recomputed=True)
    write_json(OUT/'audit.json',audit)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for backend,color in [('manual','#2867b2'),('sdpa','#d05a24')]:
        rows=[r for r in timing if r['backend']==backend]
        axes[0].plot([r['round']+1 for r in rows],[r['median_ms'] for r in rows],'o-',color=color,label=backend)
    axes[0].set_xlabel('Paired round');axes[0].set_xticks(range(1,6));axes[0].set_ylabel('JPEG-to-CPU median (ms)');axes[0].legend();axes[0].set_title('Primary: no intermediate timing barriers')
    stages=list(e2e['stage_summary']['manual']);bottom=np.zeros(2)
    for stage in stages:
        values=[e2e['stage_summary'][b][stage]['mean_ms'] for b in ('manual','sdpa')]
        axes[1].bar(['manual','sdpa'],values,bottom=bottom,label=stage.replace('_',' '));bottom+=values
    axes[1].set_ylabel('Separately instrumented mean (ms)');axes[1].set_title('Diagnostic: synchronized stages');axes[1].legend(fontsize=8,bbox_to_anchor=(1,1))
    fig.tight_layout();fig.savefig(figures/'e2e-stages.png',dpi=160);plt.close(fig)
    print(json.dumps({'aggregate':aggregates,'prediction_replays':len(audits),'paired':True},indent=2))


if __name__=='__main__':main()
