# YOLO4Bio · Reference-guided nuclei segmentation on PanNuke

YOLO4Bio is a completed study of whether a reference box can select inflammatory or epithelial nuclei in another H&E tile. **The fusion was implemented and reproduced. The experiments did not establish a stable improvement over the original YOLOE head or reliable selection of both types with unseen references.** The protocols, predictions, negative results and replay tools are archived here.

## Working baseline

| Part | Configuration |
| --- | --- |
| Model | YOLOE-v8s-seg with a YOLOv13 HyperACE residual before its segmentation head. The adapter reduces the three feature scales to 32 channels, computes context and projects it back through zero-initialized residual gates. |
| Prompts | YOLOE SAVPE encodes reference boxes. The three-shot condition averages and renormalizes the three embeddings for each type. |
| Adaptation | Freeze the YOLOE backbone, neck and SAVPE. Train the selected YOLOE head branches and adapter on 174 PanNuke queries, with AdamW at 0.0001, 10 epochs and 384-pixel inputs. Report seeds 17 and 31. |
| Working inference | Inflammatory / epithelial confidence cutoffs **0.02 / 0.002**, independent box NMS at **0.20 IoU**, maximum 150 results per prompt. |
| Controls | Original YOLOE head and a similarly sized convolutional adapter. The working fusion serves as the reference for later experiments. |

The original pilot used confidence 0.05 and NMS IoU 0.50 at the lower learning rate. Later tuning established the working inference settings above. Scores in the archive use each experiment's stated settings. The score calibrators, type offset, prompt bias, FiLM and neck/SAVPE unfreezing are archived comparisons. [Model](model.py) · [Training protocol](PROTOCOL.md) · [Threshold policy](tuning/README.md)

## Results and evidence

| Question | Result | Record |
| --- | --- | --- |
| Does HyperACE improve mask quality? | On 96 original test tiles, HyperACE gained **10.92 PQ points** over the head at learning rate 0.001. At 0.0001, the head, convolution and HyperACE scored **23.53 / 23.65 / 23.60**. The HyperACE-minus-head interval was [−0.09, +0.22] points. | [Original results](evidence/results.json) · [Learning-rate check](SENSITIVITY.md) · [Lower-rate results](evidence/lower-lr/results.json) |
| Does changing the prompt recover the intended type? | On 274 previously unused mixed tiles, the own-minus-opposite recall differences were **−8.10 pp inflammatory / +5.54 pp epithelial**. With matched output counts the differences were +0.93 / +1.26 pp, a descriptive check of the effect of output volume. | [Paired reference swap](switch/README.md) |
| Are masks available before filtering? | On those 274 tiles, raw coverage was **88.71% / 88.65%** at mask IoU > 0.50. On geometrically matched anchors, the probability-margin and logit-margin within-tile AUROCs were **0.553 / 0.700**. | [Coverage and ranking](candidates/README.md) |
| Did the threshold policy or score calibration improve both classes? | The per-type confidence policy improved mean recall and F1 for both classes on the 137-tile internal audit, with four improvements in **3/6** seed/bank combinations. On another 128 images the policy scored **29.25% / 43.51%** instance F1. Three joint calibrators scored lower. A later type-only reanalysis on those 128 images fell from **53.06% to 50.46%** conditional balanced accuracy with a fitted scalar offset. | [Threshold audit](tuning/README.md) · [Score calibration](calibration/README.md) · [Type offset](typing/README.md) |
| Did the prompt-conditioning stages pass? | A passed the initialization check. B's prompt bias gained **0.19 pp**, below its +1 pp gate. In C, three FiLM-trained arms changed AUROC by **−0.80 / −0.62 / −0.51 pp** with FiLM bypassed at inference. D's paired unfreezing contrast was **−1.26 pp**. E's full fold-3 evaluation was not run. | [Stages A, B and D](prompt-conditioning-REPORT.md) · [Revised Stage C](prompt-conditioning-STAGE-C.md) |
| Did the final diagnostic scan improve the detector? | Over 55 settings, confidence **0.10** and NMS IoU **0.20** maximized the high-IoU candidate fraction. Compared with the diagnostic control at 0.02 / 0.20, conditional paired AUROC rose **3.71 pp**, while matches fell from **16,109 to 7,295** and both class F1 scores fell. It remains an archived threshold trade-off. | [Appendix I diagnosis and scan](diagnostic-REPORT.md) |

![Measured mask PQ and paired contrasts for the two learning rates](evidence/comparison.png)

Interpret the readouts at their stated level. Raw mask coverage asks whether *any* candidate matches a labelled nucleus. Conditional AUROC ranks the nuclei available for comparison. Instance F1 also counts missed nuclei and false outputs. The pilot's 174 training, 48 calibration and 96 evaluation queries form one fold rotation. The two follow-up image sets were initially unused and later reused for diagnostics. Hashes establish separation at the image level. Intervals condition on these tiles, checkpoints and reference banks. The study covers two labelled nucleus types in PanNuke. [Pilot split](evidence/split.json) · [274-tile manifest](evidence/switch/split.json) · [Calibration-study manifest](evidence/score-calibration/split.json)

## Reproduction and archive

With the study environment installed, run these commands from the repository root to list entries and verify the project and saved parameter history.

```bash
python3 tools/lab.py show pannuke-fusion
python3 tools/lab.py test pannuke-fusion
python3 tools/lab.py run pannuke-fusion parameter-history
```

The stage reports in the table give replay commands for their saved predictions and per-tile counts. The [parameter archive](candidates/EVALUATION.md) preserves all 50 historical runs, and the [mask example](evidence/mixed-tile.png) shows the pilot's two prompt outputs on the same tile. Checkpoint paths, selected references and per-run hashes are recorded with the corresponding stage.

### Rebuild the pilot

Initialize the pinned upstream submodules and prepare the YOLOE environment and the `yoloe-v8s-seg.pt` checkpoint using the [YOLOE reproduction guide](../../projects/yoloe/README.md). Run the following from the study directory to create the study environment.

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

The three checksummed input shards total 833 MB. Fitting uses CUDA and stores weights in the Git-ignored `runs/` directory. Run `score.py` without `--from-predictions` to aggregate committed tile statistics without loading weights or downloading the images. Use `--lower-lr` for the lower-rate results.

## Dataset credit

The tiles and annotations come from Gamper et al., *PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and Classification* (2019), and *PanNuke Dataset Extension, Insights and Baselines* (2020). PanNuke-derived study data retain the dataset's CC BY-NC-SA 4.0 terms. Original H&E inputs are prepared locally from the pinned Parquet conversion. [Dataset and usage terms](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) · [2019 paper](https://doi.org/10.1007/978-3-030-23937-4_2) · [2020 paper](https://arxiv.org/abs/2003.10778) · [Pinned conversion](https://huggingface.co/datasets/RationAI/PanNuke/tree/1f498f7bd6a85ef5f204c592b41ac881eab61005)
