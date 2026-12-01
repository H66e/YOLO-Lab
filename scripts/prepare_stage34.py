"""Separate train/dev/report data without altering stage-2 artifacts."""
import concurrent.futures
import hashlib
import json
import random
import zipfile
import zlib
from pathlib import Path
from prepare_data import ROOT, IMAGE_URL, index, extract

OUT = ROOT / 'artifacts/stage34'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    archive = ROOT / 'data/coco128.zip'
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('COCO128 CRC check failed')
        dest = ROOT / 'data'
        for name in z.namelist():
            if not (dest / name).resolve().is_relative_to(dest.resolve()):
                raise ValueError('Unsafe ZIP path')
        z.extractall(dest)
    train_paths = sorted((ROOT / 'data/coco128/images/train2017').glob('*.jpg'))
    assert len(train_paths) == 128
    train = [{'id': int(p.stem), 'path': str(p.relative_to(ROOT)), 'sha256': sha(p),
              'label_path': str((ROOT / 'data/coco128/labels/train2017' / (p.stem + '.txt')).relative_to(ROOT)),
              'label_sha256': (sha(ROOT / 'data/coco128/labels/train2017' / (p.stem + '.txt')) if (ROOT / 'data/coco128/labels/train2017' / (p.stem + '.txt')).exists() else None)} for p in train_paths]
    old = json.loads((ROOT / 'artifacts/data-manifest.json').read_text())
    report_ids = {im['id'] for im in old['images']}
    coco = json.loads((ROOT / 'data/coco/annotations/instances_val2017.json').read_text())
    available = sorted([im for im in coco['images'] if im['id'] not in report_ids], key=lambda im: im['id'])
    chosen = sorted(random.Random(20261201).sample(available, 64), key=lambda im: im['id'])
    dev_ids = {im['id'] for im in chosen}
    assert not report_ids & dev_ids
    assert not {im['id'] for im in train} & (report_ids | dev_ids)
    entries = index(IMAGE_URL, 815585330)
    def fetch(im):
        target = ROOT / 'data/coco/images/val2017' / im['file_name']
        info = entries['val2017/' + im['file_name']]
        if not target.exists() or zlib.crc32(target.read_bytes()) != info.CRC:
            target.write_bytes(extract(IMAGE_URL, info))
        return {'id': im['id'], 'path': str(target.relative_to(ROOT)), 'sha256': sha(target)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        dev = list(pool.map(fetch, chosen))
    annotations = [a for a in coco['annotations'] if a['image_id'] in dev_ids]
    subset = {**coco, 'images': chosen, 'annotations': annotations}
    ann_path = ROOT / 'data/coco/annotations/stage34_dev.json'
    ann_path.write_text(json.dumps(subset))
    categories = sorted(coco['categories'], key=lambda c: c['id'])
    class_idx = {c['id']: i for i, c in enumerate(categories)}
    image_meta = {im['id']: im for im in chosen}
    labels = {im['id']: [] for im in chosen}
    for a in annotations:
        if a.get('iscrowd', 0):
            continue
        im = image_meta[a['image_id']]
        x, y, w, h = a['bbox']
        x1, y1, x2, y2 = max(0, x), max(0, y), min(im['width'], x+w), min(im['height'], y+h)
        if x2 <= x1 or y2 <= y1:
            continue
        box = [(x1+x2)/(2*im['width']), (y1+y2)/(2*im['height']), (x2-x1)/im['width'], (y2-y1)/im['height']]
        labels[im['id']].append(f"{class_idx[a['category_id']]} " + ' '.join(f'{v:.8f}' for v in box))
    for im in dev:
        p = ROOT / 'data/coco/labels/val2017' / f"{im['id']:012d}.txt"
        p.write_text('\n'.join(labels[im['id']])+'\n')
        im['label_path'], im['label_sha256'] = str(p.relative_to(ROOT)), sha(p)
    report = [{'id': im['id'], 'path': 'data/coco/images/val2017/' + im['file_name'], 'sha256': im['sha256']} for im in old['images']]
    for split in (train, dev, report):
        for item in split:
            assert sha(ROOT / item['path']) == item['sha256']
    sets = [set(x['sha256'] for x in split) for split in (train, dev, report)]
    assert all(not sets[i] & sets[j] for i in range(3) for j in range(i+1,3))
    folder = ROOT / 'data/stage34'
    folder.mkdir(exist_ok=True)
    for name, records in [('train', train), ('dev', dev), ('report', report)]:
        (folder / f'{name}.txt').write_text(''.join(str(ROOT / im['path'])+'\n' for im in records))
    config = {'path': str(ROOT / 'data'), 'train': str(folder/'train.txt'), 'val': str(folder/'dev.txt'),
              'test': str(folder/'report.txt'), 'names': {i:c['name'] for i,c in enumerate(categories)}}
    (folder / 'dataset.yaml').write_text(json.dumps(config, indent=2))
    manifest = {'train_source': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip',
                'train_zip_sha256': sha(archive), 'development_selection_seed': 20261201,
                'stage2_manifest_sha256': sha(ROOT / 'artifacts/data-manifest.json'),
                'dev_annotation': str(ann_path.relative_to(ROOT)), 'dev_annotation_sha256': sha(ann_path),
                'report_annotation': old['subset_annotation'], 'report_annotation_sha256': old['subset_annotation_sha256'],
                'counts': {'train':128,'dev':64,'report':128},
                'id_overlap': False, 'image_sha256_overlap': False, 'train': train, 'dev': dev, 'report': report}
    (OUT / 'data-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Prepared disjoint train=128, dev=64, report=128', flush=True)


if __name__ == '__main__':
    main()
