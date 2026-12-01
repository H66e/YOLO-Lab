"""Create a fixed, held-out COCO val2017 subset without downloading train2017."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import random
import struct
import zipfile
import zlib
from pathlib import Path
from download import request_range

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://s3.amazonaws.com/images.cocodataset.org'
IMAGE_URL = BASE + '/zips/val2017.zip'
ANN_URL = BASE + '/annotations/annotations_trainval2017.zip'


class RemoteZipFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
    def seekable(self):
        return True
    def readable(self):
        return True
    def tell(self):
        return self.pos
    def seek(self, offset, whence=0):
        self.pos = (0 if whence == 0 else self.pos if whence == 1 else self.size) + offset
        return self.pos
    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b''
        content = request_range(self.url, self.pos, end - 1)
        self.pos = end
        return content


def index(url, size):
    with zipfile.ZipFile(RemoteZipFile(url, size)) as archive:
        return {x.filename: x for x in archive.infolist()}


def extract(url, info):
    # ZIP local header: 30 bytes, variable name and extra fields, then payload.
    header = request_range(url, info.header_offset, info.header_offset + 29)
    if header[:4] != b'PK\x03\x04':
        raise ValueError('Invalid ZIP local header')
    name_len, extra_len = struct.unpack_from('<HH', header, 26)
    start = info.header_offset + 30 + name_len + extra_len
    spans = [(s, min(s + 256 * 1024, start + info.compress_size) - 1)
             for s in range(start, start + info.compress_size, 256 * 1024)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pieces = list(pool.map(lambda pair: request_range(url, *pair), spans))
    compressed = b''.join(pieces)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(compressed, -15)
    elif info.compress_type == zipfile.ZIP_STORED:
        content = compressed
    else:
        raise ValueError('Unsupported ZIP compression')
    if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
        raise ValueError('ZIP checksum mismatch')
    return content


def main(count, seed):
    dest = ROOT / 'data/coco'
    annotations = dest / 'annotations'
    annotations.mkdir(parents=True, exist_ok=True)
    full = annotations / 'instances_val2017.json'
    if not full.exists():
        entries = index(ANN_URL, 252907541)
        full.write_bytes(extract(ANN_URL, entries['annotations/instances_val2017.json']))
    coco = json.loads(full.read_text())
    images = sorted(coco['images'], key=lambda x: x['id'])
    if not 1 <= count <= len(images):
        raise ValueError('count must be between 1 and 5000')
    chosen = sorted(random.Random(seed).sample(images, count), key=lambda x: x['id'])
    ids = {x['id'] for x in chosen}
    categories = sorted(coco['categories'], key=lambda x: x['id'])
    mapping = {c['id']: i for i, c in enumerate(categories)}
    subset = {**coco, 'images': chosen,
              'annotations': [a for a in coco['annotations'] if a['image_id'] in ids]}
    subset_file = annotations / f'instances_val2017_{count}_seed{seed}.json'
    subset_file.write_text(json.dumps(subset))
    image_dir = dest / 'images/val2017'
    label_dir = dest / 'labels/val2017'
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    entries = index(IMAGE_URL, 815585330)
    def fetch(im):
        target = image_dir / im['file_name']
        info = entries['val2017/' + im['file_name']]
        if not target.exists() or zlib.crc32(target.read_bytes()) != info.CRC:
            target.write_bytes(extract(IMAGE_URL, info))
        return {'id': im['id'], 'file_name': im['file_name'],
                'sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        manifest_images = list(pool.map(fetch, chosen))
    lookup = {im['id']: im for im in chosen}
    labels = {im['id']: [] for im in chosen}
    for a in subset['annotations']:
        if a.get('iscrowd', 0):
            continue
        im = lookup[a['image_id']]
        x, y, w, h = a['bbox']
        x1, y1 = max(0., x), max(0., y)
        x2, y2 = min(float(im['width']), x + w), min(float(im['height']), y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        box = [(x1 + x2) / (2 * im['width']), (y1 + y2) / (2 * im['height']),
               (x2 - x1) / im['width'], (y2 - y1) / im['height']]
        labels[a['image_id']].append(str(mapping[a['category_id']]) + ' ' + ' '.join(f'{v:.8f}' for v in box))
    for im in chosen:
        (label_dir / (Path(im['file_name']).stem + '.txt')).write_text('\n'.join(labels[im['id']]) + '\n')
    list_file = dest / f'val{count}_seed{seed}.txt'
    list_file.write_text(''.join('./images/val2017/' + im['file_name'] + '\n' for im in chosen))
    config = {'path': str(dest), 'train': str(list_file), 'val': str(list_file),
              'names': {i: c['name'] for i, c in enumerate(categories)}}
    # JSON is valid YAML. This config is for validation only; train is a schema placeholder.
    (dest / 'subset.yaml').write_text(json.dumps(config, indent=2))
    manifest = {'dataset': 'COCO val2017', 'count': count, 'seed': seed,
                'selection': 'random.Random(seed).sample(sorted(images, key=id), count)',
                'annotation_url': ANN_URL, 'image_archive_url': IMAGE_URL,
                'annotation_sha256': hashlib.sha256(full.read_bytes()).hexdigest(),
                'subset_annotation_sha256': hashlib.sha256(subset_file.read_bytes()).hexdigest(),
                'subset_annotation': str(subset_file.relative_to(ROOT)),
                'use': 'validation only; no training', 'images': manifest_images}
    (ROOT / 'artifacts/data-manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Prepared {count} held-out val2017 images, seed={seed}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    main(args.count, args.seed)
