"""Re-evaluate archived predictions without a GPU or checkpoint."""
import gzip
import hashlib
import json
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    manifest = json.loads((ROOT / 'artifacts/data-manifest.json').read_text())
    baseline = json.loads((ROOT / 'artifacts/baseline.json').read_text())
    raw = gzip.decompress((ROOT / 'artifacts/predictions.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest() == baseline['prediction_sha256']
    path = ROOT / manifest['subset_annotation']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['subset_annotation_sha256']
    gt = COCO(str(path))
    evaluator = COCOeval(gt, gt.loadRes(json.loads(raw)), 'bbox')
    evaluator.params.imgIds = sorted(im['id'] for im in manifest['images'])
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    assert abs(float(evaluator.stats[0]) - baseline['coco_metrics']['AP']) < 1e-10
    print('Archived prediction AP matches baseline.json.')
