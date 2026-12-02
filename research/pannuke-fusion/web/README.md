# PanNuke parameter dashboard

Run paired inference experiments on the 274 mixed tiles from the candidate diagnostic. The page uses the four fitted checkpoints and the three unseen reference banks. Each run applies the chosen thresholds to all 3,024 anchors on every tile, reruns box NMS and mask matching, and compares the outcome with the original operating point for the same model, seed, reference bank and shot count.

## Start from the repository root

```bash
python3 tools/lab.py run pannuke-fusion dashboard
```

Open [the local dashboard](http://127.0.0.1:8765/). For another port, append `--port 8766`. The server binds to loopback. Use the [study environment and fitted assets](../README.md#reproduction) and [materialized switch tiles and references](../switch/README.md#reproduce-the-readout). The first launch builds a local cache of all raw boxes, probabilities and logits on CUDA (about 355 MiB). Subsequent runs on this machine use CPU. The server checks the cache and overlap archive hashes before using them for a new evaluation.

## Read and change an experiment

1. Select YOLOE + HyperACE or the native YOLOE head, seed 17 or 31, an unseen bank, and one or three reference boxes per class.
2. Optionally enable **为上皮核使用独立置信度** to set different cutoffs for the two types. Change the confidence cutoff, box NMS IoU, per-prompt output cap, or mask-matching IoU. Scores and matching use strict greater-than cutoffs. NMS runs separately for each reference type. The confidence and NMS controls affect the predictions. The mask IoU control changes the criterion used to judge them.
3. Choose probability or logit difference to read out class ordering on the **same geometrically matched candidates**, before confidence filtering. This selector changes the AUC calculation. The two prompt detection runs still apply their own sigmoid scores.
4. Click **运行实验**. Compare raw, qualified and final mask coverage for each class. The precision/recall/F1 table uses one-to-one matches to the union of both types. AUROC gives equal weight to tiles containing a matched instance of each type. The preview shows annotated nuclei recovered or missed by the selected run. Local H&E tiles provide the image background when available.
5. Select a prior row to restore its settings and results, or export JSON for the full per-tile readout. Results persist under `runs/candidate-dashboard/experiments/`. Identical parameters and inputs reuse the same saved run. Model weights and reference banks stay fixed during a dashboard experiment.

The tuning panel reports the [confidence/NMS study](../tuning/README.md) over six groups. Its presets run on the single seed/bank selected below. Choose selection, internal audit, or all images in the study table. The image halves were both explored previously. History shows each type’s recall and F1, and exported JSON includes any separate epithelial cutoff.

## Experiments run through the page's API

These runs used the frozen HyperACE checkpoint with seed 17, 274 tiles, three references per type, mask and NMS IoU both 0.50 and an output cap of 150. Each comparison changes one setting within a reference bank.

| Bank 1 confidence cutoff | Inflammatory precision / recall / F1 | Epithelial precision / recall / F1 |
| --- | ---: | ---: |
| 0.05 | 28.85 / 54.38 / 37.70% | 39.23 / 10.92 / 17.08% |
| 0.02 | 23.84 / 66.04 / 35.04% | 40.60 / 21.26 / 27.91% |

The lower cutoff admitted 4,110 inflammatory-prompt masks, up from 2,797, and 2,552 epithelial-prompt masks, up from 1,356. Extra detections improved epithelial F1, while inflammatory precision and F1 fell. On bank 2 at the original threshold, switching the fixed-candidate readout from probability difference to logit difference changed AUROC from **0.400** to **0.584**. Detection counts and recall stayed the same, as intended for this readout. These are exploratory measurements on the same tiles.

We checked the original operating point across both models, both seeds, all three banks and both shot counts. Detection and true-positive counts agreed with the archived switch predictions in **13,152 tile/prompt comparisons**. Desktop and mobile browser checks exercised a real parameter change, tile selection, history, reset and JSON export. [Measured runs](../evidence/candidates/dashboard-experiments.json) · [Verification script](../dashboard_verify.py) · [Fixed-candidate report](../candidates/README.md)
