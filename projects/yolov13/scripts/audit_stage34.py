"""CPU-only recomputation and protocol audit of the published stage-3/4 evidence."""
import gzip
import hashlib
import json
import statistics
from pathlib import Path
from experiment_utils import ROOT,OUT,verify_data,coco_metrics,sha,write_json,now

if __name__=='__main__':
    manifest=verify_data()
    metrics_files=sorted((OUT/'evaluations').glob('*/metrics.json'))
    audited=[]
    for path in metrics_files:
        report=json.loads(path.read_text())
        raw=gzip.decompress((path.parent/'predictions.json.gz').read_bytes())
        assert hashlib.sha256(raw).hexdigest()==report['prediction_sha256']
        predictions=json.loads(raw)
        ids={im['id'] for im in manifest[report['split']]}
        assert len(ids)==report['count'] and len(predictions)==report['prediction_count']
        assert all(p['image_id'] in ids and len(p['bbox'])==4 and p['bbox'][2]>=0 and p['bbox'][3]>=0 and 0<=p['score']<=1 for p in predictions)
        recomputed=coco_metrics(ROOT/manifest[report['split']+'_annotation'],predictions,ids)
        error=max(abs(recomputed[k]-v) for k,v in report['coco'].items())
        assert error<1e-10,(path,error)
        audited.append({'name':path.parent.name,'prediction_count':len(predictions),'max_metric_error':error})
    config=json.loads((ROOT/'configs/stage34.json').read_text())
    variants=config['variants']+list(json.loads((ROOT/'configs/stage34-followup.json').read_text())['variants'])
    checked_weights=0
    for variant in variants:
        fingerprints=[]
        for seed in config['seeds']:
            folder=OUT/'training'/f'{variant}_seed{seed}'
            run=json.loads((folder/'run.json').read_text())
            assert run['status']=='completed' and run['epochs_completed']==30
            assert run['train_loader_generator_seed']==6148914691236517205+seed
            assert run['train_images']==128 and run['dev_images']==64
            if (ROOT/run['best_checkpoint']).exists():
                assert sha(ROOT/run['best_checkpoint'])==run['best_checkpoint_sha256']
                checked_weights+=1
            fingerprints.append(run['train_loader_generator_seed'])
        assert len(set(fingerprints))==3
    for seed in config['seeds']:
        a=json.loads((OUT/'training'/f'scratch_seed{seed}'/'run.json').read_text())
        b=json.loads((OUT/'training'/f'scratch_no_fullpad_seed{seed}'/'run.json').read_text())
        assert a['initial_state_sha256']==b['initial_state_sha256']
        history=json.loads((OUT/'training'/f'scratch_no_fullpad_seed{seed}'/'gate-history.json').read_text())
        assert len(history)==30 and all(all(v==0 for v in epoch['gates'].values()) for epoch in history)
    selection=json.loads((OUT/'optimization-selection.json').read_text())
    timing=json.loads((OUT/'timing.json').read_text())
    protocol=config['optimization']
    assert len(timing['results'])==protocol['rounds']*len(protocol['candidates'])
    eligible=[]
    base=selection['development_and_timing']['manual_fp32_640']
    for c in protocol['candidates']:
        name=c['name']
        r=selection['development_and_timing'][name]
        rows=[x for x in timing['results'] if x['candidate']==name]
        assert len(rows)==5 and all(len(x['milliseconds'])==50 for x in rows)
        assert statistics.median([v for row in rows for v in row['milliseconds']])==r['median_ms']
        valid=100*(base['dev_AP']-r['dev_AP'])<=0.2 and 100*(1-r['median_ms']/base['median_ms'])>=5
        assert valid==r['eligible']
        if valid: eligible.append(name)
        eval_report=json.loads((OUT/'evaluations'/f'opt_{name}_report'/'metrics.json').read_text())
        if not selection.get('report_metrics_preexisting',False):
            assert eval_report['started_at']>selection['selected_at']
    expected=min(eligible,key=lambda name:selection['development_and_timing'][name]['median_ms']) if eligible else 'manual_fp32_640'
    assert expected==selection['selected']
    result={'audited_at':now(),'status':'passed','split_disjointness':True,'formal_training_runs':15,
            'locally_verified_checkpoints':checked_weights,'paired_initialization_verified':True,
            'distinct_loader_seeds_verified':True,'optimization_selection_recomputed':True,
            'coco_evaluations_recomputed':len(audited),'evaluations':audited}
    write_json(OUT/'audit.json',result)
    print(json.dumps(result,indent=2))
