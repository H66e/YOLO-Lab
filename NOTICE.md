# Third-party attribution

The original root MIT license applies to independently written experiment utilities and documentation.

- `projects/yolov13/third_party/yolov13` references the unmodified iMoonLab implementation, pinned in Git. Its source remains under its own AGPL-3.0 license.
- `projects/yolov13/lab/attention.py` adapts `AAttn.forward` from that implementation and is **AGPL-3.0-only**, as identified by its SPDX header. `projects/yolov13/lab/trainer.py` adapts the upstream data-loader wrapper and is also AGPL-3.0-only. The root MIT license does not relicense these files. The complete AGPL text is in `projects/yolov13/third_party/yolov13/LICENSE`.
- COCO images keep their original image licenses. Published annotated images retain the attribution information in `projects/yolov13/artifacts/figures/ATTRIBUTION.md`. Training and evaluation image collections are not redistributed in this repository.
- `projects/yolov13/scripts/benchmark_e2e.py` adapts the pinned Ultralytics preprocessing and detection postprocessing pipeline and retains **AGPL-3.0-only**, as marked in its SPDX header.
- `projects/yoloe/third_party/yoloe` pins the THU-MIG YOLOE implementation (AGPL-3.0). Its vendored CLIP, Apple MobileCLIP and LVIS API retain their accompanying notices. Model weights are obtained from their publishers. COCO images and annotations retain their original terms.
- The COCO128 and COCO128-seg archives are distributed by Ultralytics. The small training experiments derive held-out polygon/box annotations and visual support boxes from those archives. Their accompanying [license text](projects/yoloe/artifacts/COCO128-LICENSE.txt) and the COCO image attributions continue to apply to the respective materials. Model predictions and measured metrics are labelled separately from reference annotations.
