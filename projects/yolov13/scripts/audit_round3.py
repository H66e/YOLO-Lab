"""CPU recomputation of complete COCO evidence and round-3 integrity checks."""
import gzip
import hashlib
import json
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from experiment_utils import ROOT,now,sha,write_json,COCO_KEYS
from lab.evaluation_cache import load_cache

OUT=ROOT/'artifacts/round3'


def main():
    manifest=json.loads((OUT/'full-data-manifest.json').read_text())
    assert manifest['count']==len(manifest['images'])==5000
    ids=sorted(x['id'] for x in manifest['images']);assert len(set(ids))==5000
    annotation=ROOT/manifest['annotation'];assert sha(annotation)==manifest['annotation_sha256']
    checked=0
    for item in manifest['images']:
        assert sha(ROOT/item['path'])==item['sha256']
        assert sha(ROOT/item['label_path'])==item['label_sha256'];checked+=1
    audited=[]
    for backend in ['manual','sdpa']:
        folder=OUT/'full-validation'/backend
        marker=json.loads((folder/'cache.json').read_text())
        result=load_cache(folder,marker['descriptor'])
        predictions=json.loads(gzip.decompress((folder/'predictions.json.gz').read_bytes()))
        assert len(predictions)==result['prediction_count']
        assert all(p['image_id'] in ids and len(p['bbox'])==4 and p['bbox'][2]>=0 and p['bbox'][3]>=0 and 0<=p['score']<=1 for p in predictions)
        gt=COCO(str(annotation));dt=gt.loadRes(predictions)
        evaluator=COCOeval(gt,dt,'bbox');evaluator.params.imgIds=ids
        evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
        recomputed=dict(zip(COCO_KEYS,map(float,evaluator.stats)))
        error=max(abs(recomputed[k]-v) for k,v in result['coco'].items());assert error<1e-10
        precision=evaluator.eval['precision'];class_error=0.
        for i,item in enumerate(result['per_class']):
            assert item['id']==evaluator.params.catIds[i]
            v=precision[:,:,i,0,2];v=v[v>=0]
            class_error=max(class_error,abs(float(v.mean())-item['AP']))
        assert class_error<1e-10
        audited.append({'backend':backend,'count':5000,'max_metric_error':error,'max_per_class_error':class_error,
                        'prediction_count':len(predictions),'cache_payload_integrity':True})
    small=json.loads((OUT/'overfit/run.json').read_text())
    assert small['status']=='completed' and small['epochs_completed']==1000 and small['batches_per_epoch']==1
    if (ROOT/small['checkpoint']).exists():assert sha(ROOT/small['checkpoint'])==small['checkpoint_sha256']
    raw=gzip.decompress((OUT/'overfit/predictions.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==small['prediction_sha256']
    expected=small['metrics']['metrics/mAP50(B)']>=.95 and small['metrics']['metrics/mAP50-95(B)']>=.70
    assert expected==small['diagnostic_passed']
    geometry=json.loads((OUT/'overfit-geometry/results.json').read_text())
    assert geometry['evaluations'][1]['input_pixels_match_training']
    assert geometry['evaluations'][1]['validation_inputs']==geometry['training_inputs']
    bn=json.loads((OUT/'overfit-bn/results.json').read_text())
    assert bn['parameter_hash_before']==bn['parameter_hash_after']
    assignment=json.loads((OUT/'overfit-assignment/results.json').read_text())
    assert all(len(mode['ground_truth'])==22 for mode in assignment['modes'])
    result={'audited_at':now(),'status':'passed','actual_image_and_label_pairs_checked':checked,
            'full_evaluations':audited,'tiny_training_steps':1000,'tiny_diagnostic_passed':expected,
            'same_pixel_geometry_check':True,'bn_parameters_unchanged':True,
            'scope':'audits archived evidence; cache replay from current runtime recorded separately'}
    write_json(OUT/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
