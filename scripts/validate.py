"""Run a frozen official-weight baseline and evaluate the exact subset with COCOeval."""
import argparse
import gzip
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.converter import coco80_to_coco91_class

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SHA256 = '6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7'


class SubsetValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.class_map = coco80_to_coco91_class()

    def eval_json(self, stats):
        # Evaluate explicitly below, with our exact image-ID list and original crowd annotations.
        return stats


def main(args):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    weights = ROOT / 'weights/yolov13n.pt'
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest != WEIGHT_SHA256:
        raise ValueError('Official checkpoint SHA-256 does not match the GitHub release digest')
    manifest = json.loads((ROOT / 'artifacts/data-manifest.json').read_text())
    for im in manifest['images']:
        path = ROOT / 'data/coco/images/val2017' / im['file_name']
        if hashlib.sha256(path.read_bytes()).hexdigest() != im['sha256']:
            raise ValueError(f'Dataset checksum mismatch: {im["file_name"]}')
    annotation = ROOT / manifest['subset_annotation']
    if hashlib.sha256(annotation.read_bytes()).hexdigest() != manifest['subset_annotation_sha256']:
        raise ValueError('Annotation checksum mismatch')
    model = YOLO(weights)
    params = sum(p.numel() for p in model.model.parameters())
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    t0 = time.perf_counter()
    metrics = model.val(validator=SubsetValidator, data=str(ROOT / 'data/coco/subset.yaml'),
                        imgsz=640, batch=8, device=args.device, workers=2,
                        conf=0.001, iou=0.7, max_det=300, half=False,
                        augment=False, rect=True, plots=True, save_json=True,
                        project=str(ROOT / 'runs'), name='baseline', exist_ok=False)
    elapsed = time.perf_counter() - t0
    predictions_path = metrics.save_dir / 'predictions.json'
    predictions = json.loads(predictions_path.read_text())
    gt = COCO(str(annotation))
    if not predictions:
        raise ValueError('No predictions; baseline must be investigated')
    dt = gt.loadRes(predictions)
    evaluator = COCOeval(gt, dt, 'bbox')
    evaluator.params.imgIds = sorted(im['id'] for im in manifest['images'])
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    report = {
        'started_at': started, 'finished_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'model': 'official YOLOv13-N pretrained checkpoint', 'weights_sha256': digest,
        'dataset': manifest['dataset'], 'images': manifest['count'], 'selection_seed': manifest['seed'],
        'protocol': {'imgsz': 640, 'batch': 8, 'device': args.device, 'half': False,
                     'conf': 0.001, 'nms_iou': 0.7, 'max_det': 300, 'augment': False, 'rect': True},
        'parameters_before_fusion': params,
        'framework_metrics': {k: float(v) for k, v in metrics.results_dict.items()},
        'coco_metrics': dict(zip(['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
                                'AR1', 'AR10', 'AR100', 'AR_small', 'AR_medium', 'AR_large'],
                               map(float, evaluator.stats))),
        'framework_speed_ms_per_image': metrics.speed,
        'validation_wall_seconds': elapsed,
        'prediction_count': len(predictions),
        'prediction_sha256': hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        'limitations': [f'{manifest["count"]}-image validation subset, not full COCO val2017',
                        'official pretrained weights, no training performed',
                        'framework metrics omit crowd labels; COCOeval uses original annotations',
                        'PyTorch runtime timing is not the paper TensorRT T4 benchmark'],
    }
    # Deterministic compression (mtime=0) keeps the raw prediction evidence small.
    (ROOT / 'artifacts/predictions.json.gz').write_bytes(gzip.compress(predictions_path.read_bytes(), mtime=0))
    (ROOT / 'artifacts/baseline.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    # First four IDs, fixed before observing detection quality; display threshold differs from AP threshold.
    sources = [str(ROOT / 'data/coco/images/val2017' / im['file_name']) for im in manifest['images'][:4]]
    outputs = model.predict(sources, imgsz=640, conf=0.25, iou=0.7, device=args.device, verbose=False)
    visual_dir = ROOT / 'artifacts/figures'
    visual_dir.mkdir(exist_ok=True)
    for output in outputs:
        output.save(filename=str(visual_dir / Path(output.path).name))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='0')
    main(p.parse_args())
