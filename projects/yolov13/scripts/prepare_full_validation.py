"""Prepare all val2017 files in separate config/manifest; preserve earlier subsets."""
import json
import zipfile
import zlib
from pathlib import Path
from experiment_utils import ROOT,sha,write_json

OUT=ROOT/'artifacts/round3'
EXPECTED_ARCHIVE_SHA256='4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05'


def main():
    archive=ROOT/'data/val2017-full.zip'
    digest=sha(archive)
    if digest!=EXPECTED_ARCHIVE_SHA256:
        raise ValueError('Unexpected val2017 archive SHA-256')
    annotation=ROOT/'data/coco/annotations/instances_val2017.json'
    coco=json.loads(annotation.read_text())
    images=sorted(coco['images'],key=lambda im:im['id'])
    assert len(images)==5000 and len({im['id'] for im in images})==5000
    categories=sorted(coco['categories'],key=lambda c:c['id'])
    mapping={c['id']:i for i,c in enumerate(categories)}
    labels={im['id']:[] for im in images};lookup={im['id']:im for im in images}
    for a in coco['annotations']:
        if a.get('iscrowd',0):continue
        im=lookup[a['image_id']];x,y,w,h=a['bbox']
        x1,y1,x2,y2=max(0.,x),max(0.,y),min(float(im['width']),x+w),min(float(im['height']),y+h)
        if x2<=x1 or y2<=y1:continue
        values=[(x1+x2)/(2*im['width']),(y1+y2)/(2*im['height']),(x2-x1)/im['width'],(y2-y1)/im['height']]
        labels[im['id']].append(str(mapping[a['category_id']])+' '+' '.join(f'{v:.8f}' for v in values))
    manifest=[]
    with zipfile.ZipFile(archive) as z:
        for im in images:
            path=ROOT/'data/coco/images/val2017'/im['file_name']
            info=z.getinfo('val2017/'+im['file_name'])
            if not path.exists() or zlib.crc32(path.read_bytes())!=info.CRC:
                path.write_bytes(z.read(info))
            label=ROOT/'data/coco/labels/val2017'/(path.stem+'.txt')
            label.write_text('\n'.join(labels[im['id']])+'\n')
            manifest.append({'id':im['id'],'path':str(path.relative_to(ROOT)),'sha256':sha(path),
                             'label_path':str(label.relative_to(ROOT)),'label_sha256':sha(label)})
    folder=ROOT/'data/round3-full';folder.mkdir(exist_ok=True)
    listing=folder/'val5000.txt'
    listing.write_text(''.join(str(ROOT/im['path'])+'\n' for im in manifest))
    write_json(folder/'dataset.yaml',{'path':str(ROOT/'data/coco'),'train':str(listing),'val':str(listing),
                                     'names':{i:c['name'] for i,c in enumerate(categories)}})
    write_json(OUT/'full-data-manifest.json',{'dataset':'COCO val2017','count':5000,
               'archive_url':'https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip','archive_sha256':digest,
               'annotation':str(annotation.relative_to(ROOT)),'annotation_sha256':sha(annotation),
               'selection':'all val2017 images sorted by ID','images':manifest,'use':'validation only'})
    print('Prepared and verified all 5000 val2017 images',flush=True)


if __name__=='__main__':main()
