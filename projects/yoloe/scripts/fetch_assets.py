"""Fetch the pinned YOLOE checkpoints and experiment inputs with the Python standard library."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/jameslahm/yoloe/resolve/b584da188a198a2e6aa0e013d3fef6d55b212603/"
ASSETS = {
    "model": (
        "weights/yoloe-v8s-seg.pt",
        HF + "yoloe-v8s-seg.pt",
        "ac2b90ed23011495a3e86d89caeb3432a15129cac8d849ba121293c8fc1e0536",
    ),
    "encoder": (
        "weights/mobileclip_blt.pt",
        "https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_blt.pt",
        "670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a",
    ),
    "transfer": (
        "weights/yoloe-v8s-seg-coco-pe.pt",
        HF + "yoloe-v8s-seg-coco-pe.pt",
        "5c3bf4d01edc93eb0250cac06cb8e062c529eefa5c065c8834ed263e0092650b",
    ),
    "prompt-free": (
        "weights/yoloe-v8s-seg-pf.pt",
        HF + "yoloe-v8s-seg-pf.pt",
        "6535c03eeeb1da417637c9f8ed732e7d9e5d2521446b4ef1423a00578bddbc20",
    ),
    "lvis": (
        "data/lvis_minival.json",
        "https://huggingface.co/GLIPModel/GLIP/resolve/66ee3ae9a3b8cee0cf78f10ef5fc9a3725db02a1/lvis_v1_minival_inserted_image_name.json",
        "02301f6ccd89d1ee3d35112cb57d000c3396f34e4073066c90b2c1fbf47b55ce",
    ),
    "val-images": (
        "data/val2017.zip",
        "https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip",
        "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
    ),
    "support": (
        "data/coco128.zip",
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
        "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e",
    ),
    "train": (
        "data/coco128-seg.zip",
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip",
        "8219f78b7d5ec2a164b2f8bca873918c34d275bc94e3bd87cf01b15d97fe1cad",
    ),
}
ANN_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name):
    is_member = name == "val-annotations"
    path, url, expected = (
        ("data/instances_val2017.json", ANN_URL, ANN_SHA) if is_member else ASSETS[name]
    )
    dest = ROOT / path
    if dest.is_file():
        if digest(dest) != expected:
            raise ValueError(f"Checksum mismatch in existing file: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent) as download:
        with urlopen(url, timeout=90) as response:
            shutil.copyfileobj(response, download)
        download.flush()
        if is_member:
            with (
                ZipFile(download.name) as archive,
                archive.open("annotations/instances_val2017.json") as src,
            ):
                return publish(src, dest, expected)
        download.seek(0)
        return publish(download, dest, expected)


def publish(src, dest, expected):
    with NamedTemporaryFile(dir=dest.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            shutil.copyfileobj(src, file)
            file.flush()
            if digest(temp) != expected:
                raise ValueError(f"Unexpected content for {dest.name}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", nargs="+", choices=[*ASSETS, "val-annotations"])
    for key in p.parse_args().assets:
        print(fetch(key).relative_to(ROOT), flush=True)
