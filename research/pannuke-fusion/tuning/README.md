# Can confidence and NMS tuning improve both types?

**Both classes improved in mean recall and F1 on the internal audit half.** The selected shared policy used confidence 0.02 and box NMS IoU 0.20. Allowing an epithelial confidence of 0.002 increased epithelial recall and F1 further. Both policies had four positive adjusted interval lower bounds on that half, but only three of six seed/bank groups improved on all four metrics. [Registered protocol](PROTOCOL.md) · [Fixed choices](../evidence/tuning/selection.json) · [Full numerical results](../evidence/tuning/results.json)

![Measured recall and F1 on the internal audit half](../evidence/tuning/audit-comparison.png)

| Policy on 137 audit tiles | Inflammatory confidence | Epithelial confidence | NMS IoU | Inflammatory recall / F1 | Epithelial recall / F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.05 | 0.05 | 0.50 | 34.67 / 30.64% | 17.88 / 23.14% |
| Shared confidence | 0.02 | 0.02 | 0.20 | 49.71 / 36.03% | 30.34 / 33.49% |
| Per-type confidence | 0.02 | 0.002 | 0.20 | 49.71 / 36.03% | 60.80 / 43.23% |
| User's thresholds, mask IoU 0.50 | 0.01 | 0.01 | 0.20 | 62.30 / 37.19% | 40.76 / 39.58% |

All rows use strict mask IoU > 0.50 for matching, the frozen HyperACE checkpoints, 150 detections per prompt and three unseen references per type. Each cell averages the metric over two seeds and three banks after pooling nuclei within its image subset. The user's threshold pair also improved all four averaged metrics. The search criterion favored the smallest of the four selection-set gains and selected a different recall/F1 tradeoff.

## Start with the actual dashboard history

The starting snapshot contains 24 existing runs, with matching IoUs ranging from 0.11 to 0.60. Most used seed 17 and bank 1. At matching IoU 0.50, lowering confidence to 0.01 increased epithelial F1 while inflammatory F1 fell. At matching IoU 0.11, the user also tried NMS from 0.20 through 0.90. The 0.90 setting admitted many duplicate candidates and reduced both F1 scores. These observations motivated a shared-confidence grid and a second policy with a separate confidence for each type. The supplied export 056a57134e7125b5 reproduced exactly. [Recorded history and export checksum](../evidence/tuning/starting-records.json)

The original export used confidence 0.01, NMS 0.20 and matching IoU 0.11, with inflammatory recall/F1 of 76.62/35.48% and epithelial recall/F1 of 32.55/37.54%. Its relaxed matching criterion differs from this round's main endpoint. In the web page, match IoU controls how predictions are judged. Confidence and NMS control which predictions survive.

## Selection and audit

A deterministic hash split assigned 137 of the 274 mixed tiles to parameter selection and 137 to the internal audit. Both halves had already been inspected in prior work and the user's dashboard experiments. Their use here supports an internal robustness check on an explored cohort.

We scanned 11 confidence values × 9 NMS values on the selection half. The per-type policy combines two confidence choices at the same NMS setting, giving 1,089 possible policies. Every policy uses common thresholds across all six seed/bank groups. We selected by the smallest improvement across inflammatory recall, inflammatory F1, epithelial recall and epithelial F1, breaking ties by mean F1 and the rules recorded in the protocol. Both selections were committed before audit scoring. [Split](../evidence/tuning/split.json) · [Grid counts](../evidence/tuning/selection-counts.npz)

For the per-type policy, audit gains in percentage points were as follows. The intervals resample whole tiles 5,000 times, keeping seeds, banks and policies paired. Marginal 98.75% intervals apply a four-endpoint Bonferroni adjustment within each policy.

| Endpoint | Gain | Adjusted interval |
| --- | ---: | ---: |
| Inflammatory recall | +15.04 pp | [+13.34, +16.85] |
| Inflammatory F1 | +5.38 pp | [+3.17, +7.40] |
| Epithelial recall | +42.92 pp | [+38.86, +47.08] |
| Epithelial F1 | +20.09 pp | [+15.80, +24.49] |

## Where the policy still loses

Across all 274 tiles, seed 17/bank 1 went from inflammatory recall/F1 **54.38/37.70%** to **65.43/35.65%** with either selected policy. Seed 31/bank 1 and seed 31/bank 3 also lost inflammatory F1. The other three groups improved all four endpoints. Better averages therefore coexist with a reference-dependent precision/recall tradeoff.

With per-type confidence across all 274 tiles, average inflammatory recall/F1 was 46.89/32.51% and epithelial recall/F1 was 62.18/45.73%, compared with 32.41/27.47% and 18.16/23.97% originally. This gain comes from the decision thresholds with the same weights and candidate masks. Generalization to fresh images and references remains open. [Per-group results](../evidence/tuning/results.json)

## Use the results in the page

The [local dashboard](http://127.0.0.1:8765/) has a tuning table with selection, audit and full-cohort results. **载入并运行** applies a policy to the currently selected seed and bank using HyperACE and three-shot prompts. Its lower result panel reports that single group's performance. The **为上皮核使用独立置信度** control also supports manual edits. History rows now include both classes' recall and F1 so previous runs can be compared directly. Existing single-confidence records still load with their original parameters. [Dashboard instructions](../web/README.md)

From the repository root, start the page with `python3 tools/lab.py run pannuke-fusion dashboard`. To reproduce the study, run these commands in `research/pannuke-fusion/` after preparing the dashboard cache.

```bash
.venv/bin/python tune_thresholds.py scan
.venv/bin/python tune_thresholds.py select
.venv/bin/python tune_thresholds.py audit
.venv/bin/python tuning_figure.py
```

For CPU-only aggregation of committed counts, run `tune_thresholds.py report`. The selection NPZ axes are group, confidence, NMS, tile, type, and statistic (TP, prediction count, GT count). Group order is seed 17 banks 1–3, then seed 31 banks 1–3. Audit count arrays use group, tile, type and statistic. The audit runner checked that every selected policy's selection-half counts agree exactly between the grid evaluator and the dashboard engine. [Audit counts](../evidence/tuning/audit-counts.npz) · [Dashboard run IDs](../evidence/tuning/runs.json)
