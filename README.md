<h1 align="center">YOLO-Lab</h1>

<p align="center"><strong>Reproducing YOLO papers on a single 12 GB GPU</strong></p>

<p align="center">
  <a href="#reproduced-results">Results</a> ·
  <a href="#inside-the-experiments">Experiments</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#data-code-and-releases">Data &amp; code</a>
</p>

<p align="center">
  <img src="projects/yolov13/artifacts/figures/000000005529.jpg" width="22%" alt="YOLOv13 detects a skier and their skis in deep snow">
  <img src="projects/yolov13/artifacts/figures/000000009448.jpg" width="27.3%" alt="YOLOv13 detects a person beneath a blue umbrella">
  <img src="projects/yolov13/artifacts/figures/000000021167.jpg" width="21.1%" alt="YOLOv13 detects two people, a tie and a wine glass at a reception">
  <img src="projects/yolov13/artifacts/figures/000000022705.jpg" width="23.9%" alt="YOLOv13 detects a person in a kitchen, misses the glass in her hand and labels an extra refrigerator">
</p>

*Four YOLOv13-N predictions on COCO val2017. At the same 0.25 confidence threshold, the wine glass is detected in the third image and missed in the fourth.* [Photo credits](projects/yolov13/artifacts/figures/ATTRIBUTION.md) · [Prediction replay](projects/yolov13/artifacts/round4-a/photo-replay.json)

Can the released checkpoints match the papers on COCO and LVIS? How much changes when we replace the attention operator or choose a different image as a visual prompt? Each project includes the pinned author code, evaluation settings, saved predictions and instructions for repeating the measurements. The detailed lab reports are in Chinese. [YOLOv13 report](projects/yolov13/README.md) · [YOLOE report](projects/yoloe/README.md)

## Reproduced results

| Model and weights | Evaluation set | Box AP | Mask AP | Measurements |
| --- | --- | ---: | ---: | --- |
| YOLOv13-N · official detector | COCO val2017 · 5,000 images | **41.59** | — | [COCO scores](projects/yolov13/artifacts/round3/full-validation/manual/metrics.json) |
| YOLOE-v8-S · open weights, 80 text prompts | COCO val2017 · 5,000 images | **33.11** | **28.59** | [COCO scores](projects/yoloe/artifacts/coco-text5000/metrics.json) |
| YOLOE-v8-S · official COCO transfer weights | COCO val2017 · 5,000 images | **35.62** | **30.31** | [COCO scores](projects/yoloe/artifacts/coco-transfer5000/metrics.json) |
| YOLOE-v8-S · open weights, 1,203 text prompts | LVIS minival · 4,809 images | **27.94**¹ | — | [LVIS scores](projects/yoloe/artifacts/lvis-text4809/metrics.json) |

COCO AP is averaged over IoU thresholds from 0.50 to 0.95 and shown on a 0–100 scale. ¹ LVIS uses **Fixed AP**, retaining up to 10,000 predictions per category across the dataset. The two YOLOE rows on COCO use the same images and evaluation pipeline. The transfer checkpoint has seen COCO training labels, which matters when interpreting its 2.51-point box AP gain. [COCO protocol](projects/yoloe/docs/coco-evaluation.md) · [LVIS protocol](projects/yoloe/docs/lvis.md)

## Inside the experiments

### YOLOv13-N · How much time does faster attention save?

Replacing the original attention calculation with PyTorch scaled dot-product attention (SDPA) gave **41.5928 → 41.5935 box AP** on the full COCO validation set. On an RTX 5070 Ti Laptop GPU, forward-pass median latency fell by **10.98%**. Timing the whole path from reading a JPEG to returning boxes on the CPU gave a **6.93% median reduction** across five paired rounds. Each backend saw the same 128 images in the same order within a round. [Paper](https://arxiv.org/abs/2506.17733) · [Latency measurements](projects/yolov13/artifacts/round4-a/e2e/summary.json)

![Five paired latency rounds for original attention and SDPA, alongside the measured time spent in each detection stage](projects/yolov13/artifacts/round4-a/figures/e2e-stages.png)

**A failure worth inspecting.** In an eight-image training run, box loss fell from 2.69 to 0.008, yet four classes still had zero AP50. A backpack measuring about 9 × 12 input pixels received two positive assignments with a combined target weight of only 2.26 × 10⁻¹². The saved per-object traces make it possible to follow that failure through training. [Training diagnostics](projects/yolov13/docs/results-round3.md) · [Resolution and input geometry](projects/yolov13/docs/results-round4-a.md)

### YOLOE-v8-S · How much does the reference image matter?

Five groups of reference images were fixed before inference. For each of six classes, three boxes from separate training images were encoded individually. On **1,000 held-out queries**, the mean of the three reference vectors, normalized to unit length, beat the average AP of the three single-reference runs in **all five groups**. The median gain was **8.92 box AP points**. The choice of reference still mattered. For dogs in group B3, the strongest single reference reached **42.75 AP**, while pooling the three gave **31.52 AP**. [Paper](https://arxiv.org/abs/2503.07465v2) · [Study design](projects/yoloe/docs/prompt-banks-protocol.md) · [Per-group results](projects/yoloe/docs/prompt-banks.md)

![Pooled minus mean single-reference box AP for five support groups, with class-level results on the 1,000-image confirmation set](projects/yoloe/artifacts/prompt-banks/paired-ap.png)

**How far the reproductions go.** The full-dataset scores above come from released checkpoints. Local training covers short multi-seed runs, linear probing and eight-image diagnostics. Training YOLOv13 from scratch on all of COCO and repeating YOLOE pretraining on Objects365 and GoldG remain open. [YOLOv13 training record](projects/yolov13/docs/results-stage34.md) · [YOLOE training record](projects/yoloe/docs/scratch-diagnostic.md) · [Roadmap](docs/roadmap.md)

## Quick start

Clone with submodules to obtain the pinned implementations. The project registry and repository checks use the Python standard library.

```bash
git clone --recurse-submodules https://github.com/H66e/YOLO-Lab.git
cd YOLO-Lab
python3 tools/lab.py list
python3 tools/lab.py show yoloe
```

### Verify a published result on CPU

The predictions and annotations for the 32-image YOLOE linear-probe holdout are included in Git. From the repository root, use Python 3.11 to recompute box and mask AP before the first training update. For a fresh checkout, create the environment with the first two commands. An existing YOLOE environment can run the final command directly.

```bash
python3.11 -m venv projects/yoloe/.venv
projects/yoloe/.venv/bin/python -m pip install numpy==1.26.4 pycocotools==2.0.8

python3 tools/lab.py run yoloe coco-replay -- \
  --annotations artifacts/probe/heldout-annotations.json \
  --run artifacts/probe/zero --verify artifacts/probe/zero/metrics.json
```

The replay gives **38.394 box AP** and **30.356 mask AP**. The verifier also checks the prediction and annotation hashes and the per-category scores. [Holdout experiment](projects/yoloe/docs/reproduce-probe.md)

### Run a model on one image

Install the selected project's dependencies and fetch its weights using the linked setup guide. Each project has its own `.venv` because the two upstream implementations both use the Python package name `ultralytics`. The launcher selects that environment and resolves arguments from the project directory. Run these examples from the repository root. [YOLOv13 setup](projects/yolov13/docs/reproduce.md) · [YOLOE setup](projects/yoloe/docs/reproduce.md)

```bash
# Detect objects using the optimized YOLOv13-N configuration.
python3 tools/lab.py run yolov13 predict -- third_party/yolov13/ultralytics/assets/bus.jpg

# Segment instances matching two English class names.
python3 tools/lab.py run yoloe predict -- third_party/yoloe/ultralytics/assets/bus.jpg \
  --names person bus --output runs/readme-bus.jpg
```

Both examples write annotated images under the selected project's `runs/` directory. Choose a fresh output filename when repeating the YOLOE example.

## Data, code and releases

| To reproduce or inspect | Start here |
| --- | --- |
| Full COCO accuracy and YOLOv13 training checkpoints | [COCO evaluation](projects/yolov13/docs/reproduce-round3.md) · [Checkpoints and training traces](https://github.com/H66e/YOLO-Lab/releases/tag/v0.4.0-round4-a) |
| YOLOE COCO and LVIS scores from raw predictions | [Full prediction archives](https://github.com/H66e/YOLO-Lab/releases/tag/v0.5.0-yoloe) · [COCO replay](projects/yoloe/docs/coco-evaluation.md) · [LVIS replay](projects/yoloe/docs/lvis.md) |
| The five-group visual-prompt study | [All 42 prediction files](https://github.com/H66e/YOLO-Lab/releases/tag/v0.5.1-yoloe-prompt-banks) · [Metrics and paired differences](projects/yoloe/artifacts/prompt-banks/metrics.json) |
| The figures on this page | [YOLOv13 data and plotting scripts](projects/yolov13/docs/figure-provenance.md) · [YOLOE data and plotting scripts](projects/yoloe/docs/figures.md) |

Each paper lives under `projects/` with its own scripts, tests and measured results in `artifacts/`. Follow-up studies belong in `research/` and can reference a baseline by commit or release. Run `python3 tools/check_repository.py` and `python3 -m unittest discover -s tests -q` from the repository root to check the project registry, documentation links and launcher. [Repository layout](docs/architecture.md) · [Research workflow](docs/research-workflow.md) · [Reproduction template](templates/reproduction.md) · [Study template](templates/study.md)

Independent experiment utilities and documentation use the MIT license. Upstream implementations, adapted files, model weights and COCO photographs retain their respective terms. [License](LICENSE) · [Third-party notices](NOTICE.md)
