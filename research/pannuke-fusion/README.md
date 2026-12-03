# Reference-guided nuclei segmentation on PanNuke

This study combines a box prompt encoded by YOLOE's SAVPE with the YOLOv13 HyperACE block. A query consists of a held-out histology tile and one or three reference boxes from other tiles. The output is an instance mask and count for each nucleus the model assigns to the requested type.

The [prespecified protocol](PROTOCOL.md) fixes the subset, comparisons, seeds and acceptance rule. The [study implementation](experiment.py) trains the unfused YOLOE segmentation head. [The adapter](model.py) runs the pinned upstream HyperACE on the three scales immediately before that head.

A follow-up evaluated **274 fresh mixed tiles** with previously unused reference boxes. The three-shot HyperACE model gained 5.54 percentage points of epithelial recall and lost 8.10 points of inflammatory recall under the corresponding prompt swap. The per-nucleus audit tracks both directions and examines how many masks each prompt returned. [Unseen-reference experiment](switch/README.md)

On the same 274 tiles, 88.71% of inflammatory and 88.65% of epithelial nuclei had a raw HyperACE candidate mask above 0.50 IoU. Ranking these fixed masks by the difference of the two prompt probabilities gave a within-tile AUROC of 0.553, with three of six seed/bank estimates below chance. [Fixed-candidate coverage and ranking](candidates/README.md)

The [command-line evaluator and archived parameter runs](candidates/EVALUATION.md) support confidence, NMS, matching and ranking experiments on all 274 mixed tiles. The former web interface has been removed after preserving all 50 saved runs and their complete per-tile records.

A [confidence and NMS study](tuning/README.md) subsequently improved both classes’ mean recall and F1 on a fixed 137-tile internal audit. The per-type policy uses confidence 0.02/0.002 and NMS 0.20, with all four improvements in three of six seed/bank groups. Its selections and per-tile evidence remain available for command-line replay.

The next [score-calibration experiment](calibration/README.md) reserved **128 new mixed images** and held one reference bank out of each scoring-model fit. Raw-logit, rank-augmented and hard-negative variants all reduced both classes' F1 relative to the frozen threshold policy. Inflammatory/epithelial F1 were **29.25/43.51** for the baseline and **9.31/19.33** for rank calibration. Increased false detections and lower inflammatory candidate coverage on the new images motivate separating foreground detection from type selection. The report preserves the development-led revision, all 18 fits, every group and the negative results.

A narrower [type-only reanalysis](typing/README.md) then fixed the baseline proposals, NMS and mask matches and changed only one scalar offset in the two-logit type decision. On those same 128 images, conditional balanced accuracy fell from **53.06% to 50.46%**, with all six groups declining. The unchanged detector keeps its original instance metrics. This experiment isolates the failure of a cross-bank type offset and preserves a clear distinction between detecting a nucleus and typing an already matched nucleus.

The [prompt-conditioning stage report](prompt-conditioning-REPORT.md) follows the separate handoff protocol. Stage B tested a prompt-conditioned bias before the YOLOE contrastive head. Its paired AUROC gain missed the gate for FiLM, triggering the documented Stage D unfreezing comparison. This work uses previously evaluated fold-2 images for stage decisions.

The [revised Stage C follow-up](prompt-conditioning-STAGE-C.md) ran eight FiLM comparison fits after the handoff changed the stage order. None cleared the +3-point AUROC gate under the specified inference policy. The prior D comparison was verified for the fallback and the full fold-3 test remained closed.

The [Appendix I diagnosis and parameter scan](diagnostic-REPORT.md) revisits the 274 mixed tiles. The selected threshold raised paired conditional AUROC by 3.71 points while dropping geometric matches and both classes' instance F1.

## What happened on held-out tiles

HyperACE improved the first training configuration. Lowering the learning rate brought the native YOLOE head up to the same performance range. On the more accurate configuration, switching between the two reference types often selected the same nuclei.

| AdamW learning rate | YOLOE head | + Convolution | + HyperACE | HyperACE minus head, 95% interval | HyperACE minus convolution, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.001, original protocol | 0.69 | 0.00 | 11.62 | +10.92 [8.84, 12.70] | +11.62 [9.48, 13.42] |
| 0.0001, validation-led repeat | 23.53 | 23.65 | 23.60 | +0.07 [−0.09, 0.22] | −0.05 [−0.20, 0.08] |

Values are **three-shot mask PQ on a 0–100 scale**. Each class pools matched IoU, true positives, false positives and false negatives over the 96 test tiles. We average the two classes equally, then the three reference banks and two training seeds. The intervals resample paired tiles 2,000 times and condition on these banks and seeds. The original setting passed both registered comparisons. At the lower learning rate both intervals include zero. [Primary results](evidence/results.json) · [Learning-rate check](evidence/lower-lr/results.json)

![Prompt swaps and paired model differences for both learning rates](evidence/comparison.png)

### How the experiment developed

1. **Define a transfer test.** In the earlier COCO study, averaging three visual references usually improved on an average single reference. PanNuke introduces a harder distinction between visually similar instances. Each tile therefore gets both prompts, including when one or both targets are absent. We fixed the protocol before fitting. [COCO reference-bank study](../../projects/yoloe/docs/prompt-banks.md) · [Pilot protocol](PROTOCOL.md)
2. **Check what actually changes.** Both adapters feed the same pretrained YOLOE head. The native head has 2,971,750 trainable parameters. The convolution and HyperACE add 80,125 and 80,131 respectively. Their zero gates gave identical decoded predictions and mask prototypes at initialization. A training-only smoke run verified finite losses and movement of the gates before the comparison. [Training records](evidence/training) · [Smoke run](evidence/smoke.json)
3. **Revisit the apparent architectural gain.** At 0.001 one convolutional fit emitted two validation masks above 0.05 and the other emitted zero, across 576 queries each. The native head produced thousands. Before scoring fold 3, we registered a tenfold decrease in learning rate for **all three arms**. The data order, initial weights, losses, bank schedule, update count and calibration grid stayed fixed within each seed. All 12 fits are reported. [Sensitivity protocol](SENSITIVITY.md) · [Validation grids](evidence/lower-lr/calibration)
4. **Check whether the masks follow the requested type.** At 0.0001 HyperACE scored 23.60 PQ with the correct three-shot reference and 22.23 with the opposite reference. On the eight test tiles containing both types, those figures were 27.70 and 28.27. In a post-hoc check, the two prompts shared 2,102 matched instances out of a union of 3,708 (56.7%, strict mask IoU > 0.5), pooled across tile, bank and seed. Predictions can have good outlines while selecting the wrong type. [Per-tile statistics](evidence/lower-lr/tile_scores.npz) · [Post-hoc error counts](evidence/error_audit.json)

### An example where counting and typing disagree

The panel uses the lowest-index test tile containing both classes, the first reference bank and seed 17. Black contours denote annotated nuclei of the requested type. Filled masks come from the fitted HyperACE model. At 0.0001 the inflammatory prompt returns seven instances for one annotated inflammatory nucleus. Several filled shapes reappear under the epithelial prompt. The original-rate model misses all 22 epithelial nuclei. [Figure and audit code](error_audit.py)

![Predicted masks and annotation contours on PanNuke tile f3-0107](evidence/mixed-tile.png)

Across the entire test subset, the lower-rate HyperACE model has 30.67 instance F1 points. Its mean absolute count error is 4.13 nuclei per tile and requested type. Always predicting zero gives 2.22 on these sparse queries. Three-shot and one-shot PQ are 23.60 and 23.84 respectively. The paired three-minus-one change varies from −7.36 to +5.41 points across the six bank/seed pairs. Counts and subtype selection both need work before this system could support image quantification. [Per-type and per-bank results](evidence/lower-lr/results.json)

### What these data support

| Fold | Query tiles | Tiles with both types | Inflammatory nuclei | Epithelial nuclei |
| --- | ---: | ---: | ---: | ---: |
| 1, head adaptation | 174 | 9 | 311 | 317 |
| 2, threshold calibration | 48 | 4 | 294 | 122 |
| 3, final scoring | 96 | 8 | 195 | 232 |

Another 18 fold-1 tiles supply the reference boxes. None of the 336 selected tiles share a decoded RGB hash. The supervision includes every labelled instance of the two target classes in the training queries. The one- and three-shot counts describe **inference prompts**. The same three banks appear during adaptation and testing. The split supports a tile-level comparison on a subset of one official fold rotation. Patient identifiers and unseen-bank generalization were outside this evaluation. All six lower-rate validation runs chose 0.05, the bottom of the confidence grid. The [unseen-reference follow-up](switch/README.md) evaluates new banks on the remaining mixed tiles of fold 3. [Split and exact boxes](evidence/split.json) · [Reference embedding cosines](evidence/prompt_audit.json)

## Reproduction

From the repository root, initialize both upstream submodules and set up the YOLOE environment and open `yoloe-v8s-seg.pt` checkpoint as described in the [YOLOE reproduction](../../projects/yoloe/README.md). The commands below create a small study environment that uses those installed packages. Run the heredoc from the study directory.

```bash
cd research/pannuke-fusion
../../projects/yoloe/.venv/bin/python -m venv .venv
.venv/bin/python - <<'PYENV'
from pathlib import Path
import site
import sys
version = f"python{sys.version_info.major}.{sys.version_info.minor}"
base = (Path("../../projects/yoloe/.venv/lib") / version / "site-packages").resolve(strict=True)
(Path(site.getsitepackages()[0]) / "yoloe-base.pth").write_text(f"import site; site.addsitedir({str(base)!r})\n")
PYENV
.venv/bin/python -m pip install pyarrow==18.1.0
.venv/bin/python prepare.py
.venv/bin/python experiment.py smoke
.venv/bin/python experiment.py fit
.venv/bin/python experiment.py fit --lower-lr
.venv/bin/python experiment.py test
.venv/bin/python experiment.py test --lower-lr
.venv/bin/python score.py --from-predictions
.venv/bin/python score.py --from-predictions --lower-lr
.venv/bin/python figure.py
.venv/bin/python error_audit.py
```

The three checksummed Parquet inputs total 833 MB. The runner caches features in CPU memory, fits on CUDA and keeps checkpoints under the ignored `runs/` directory. `score.py` with no arguments aggregates the committed per-tile statistics without loading a checkpoint or downloading the dataset. To match masks again, prepare the tiles first and use `--from-predictions`. This also verifies each saved validation stream against its SHA-256 and replays its entire calibration grid. Pass `--lower-lr` for the second comparison. Prediction JSONL rows contain tile ID, zero-based bank, shot count, PanNuke class ID and a list of confidence/COCO compressed-RLE pairs, all on the original 256 × 256 grid. The per-run score arrays use axes correct/swapped, bank, shot, class, tile, and additive statistic. The bundled `ids` and `components` arrays describe the last two axes. A class/bank with zero matches gets a zero placeholder for matched IoU in the JSON. Interpret that conditional metric alongside TP and recall.

## Dataset credit

The tiles and annotations originate from Gamper et al., *PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and Classification* (2019), and Gamper et al., *PanNuke Dataset Extension, Insights and Baselines* (2020). The source is for noncommercial research under CC BY-NC-SA 4.0. This repository records fold row indices and selected labels and distributes model predictions. Original H&E tiles are downloaded locally. PanNuke-derived study data are offered under the same license. [Dataset and usage terms](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) · [2019 paper](https://doi.org/10.1007/978-3-030-23937-4_2) · [2020 paper](https://arxiv.org/abs/2003.10778) · [RationAI conversion](https://huggingface.co/datasets/RationAI/PanNuke/tree/1f498f7bd6a85ef5f204c592b41ac881eab61005)
