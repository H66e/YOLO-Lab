"""Find and segment the given English class names in one image with the pinned YOLOE model."""

import argparse
from contextlib import chdir
from pathlib import Path

import torch
from fetch_assets import ASSETS, ROOT, digest
from ultralytics import YOLOE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--output", type=Path, default=ROOT / "runs/prediction.jpg")
    args = p.parse_args()
    if not args.image.is_file() or not 0 <= args.conf <= 1:
        p.error("Supply an existing image and a confidence threshold in [0, 1]")
    if args.output.exists():
        p.error("Choose a new output image path")
    paths = {}
    for key in ("model", "encoder"):
        name, _, expected = ASSETS[key]
        path = ROOT / name
        if digest(path) != expected:
            raise ValueError(f"Unexpected checksum for {name}")
        paths[key] = path
    torch.set_num_threads(2)
    detector = YOLOE(str(paths["model"])).to(args.device)
    with chdir(paths["encoder"].parent):
        vectors = detector.get_text_pe(args.names)
    detector.set_classes(args.names, vectors)
    result = detector.predict(
        str(args.image.resolve()),
        imgsz=640,
        conf=args.conf,
        device=args.device,
        retina_masks=True,
        verbose=False,
    )[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(args.output))
    print(f"{len(result.boxes)} instances. Overlay saved to {args.output}")


if __name__ == "__main__":
    main()
