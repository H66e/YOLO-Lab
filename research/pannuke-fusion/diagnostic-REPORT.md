# Appendix I diagnostic and parameter scan

This report follows the supplied `claude4Bio` handoff. It uses the existing 274 mixed PanNuke tiles, the lower-rate HyperACE checkpoints (seeds 17 and 31), and all three previously recorded unseen three-shot reference banks. This is a reanalysis of the same tiles. The SHA-256-verified cache supplies the full, pre-NMS scores and boxes. The committed candidate archive supplies exact native-mask and ground-truth intersections. Together these inputs reproduce the required readouts without rebuilding a JSONL of the same predictions or retraining checkpoints.

## Diagnostic

| Question | Measured result |
| --- | --- |
| Q1, raw confidence | There were 4,971,456 raw scores per prompt type. Scores at least 0.02 were 1.98% inflammatory and 2.81% epithelial. Means were 0.00281 and 0.00298. |
| Q2, GT geometry | Kept the continuous distance to the edge and area for all 6,357 GT nuclei. P25 and P75 mask areas were 224 and 598 px². Boundary and density grouping and the Q2 FN operating point remain pending as directed. |
| Q3, appendix grid | Scanned the exact 5×4 grid. The highest fraction of retained candidates with strict IoU > 0.50 was 72.20% at confidence 0.05 and NMS IoU 0.10. This fraction describes the retained set. |
| Q4, conditional typing | At confidence > 0.02, NMS IoU 0.20 and strict mask IoU > 0.50, conditional type accuracy was 41.11% inflammatory and 63.84% epithelial. Mean within-tile probability-margin AUROC was 58.54% on 1,113 eligible image/seed/bank records. |

The Q1 denominator includes every anchor score, including low-scoring background anchors. At Q4's operating point, NMS plus the output cap removed 84.93% and 85.97% of the confidence-passing high-IoU candidates for the two prompt streams. This measures candidate-level attrition, and several such candidates can cover the same nucleus. Q3 preserves coverage counts before confidence, after confidence, and after NMS separately. Q4 uses geometry-only, one-to-one matching to the two-type union. The predicted type is the originating output stream, with score order for geometry ties. AUROC uses the two-prompt probability margin, and excludes rows in which only one class matched. [Diagnostic JSON and evidence](evidence/diagnostic_274_mixed_unseen_ref/diagnostic_report.json)

The code rule in appendix I.1 routes to parameter tuning because the best Q3 high-IoU fraction exceeds 30%. Appendix I.3's low-confidence and low-typing-accuracy symptoms both apply. The user explicitly selected the I.1 priority and the parameter route.

## Confirmed parameter scan

The user approved eleven confidence cutoffs (0.001, 0.002, 0.005, 0.009, 0.01, 0.02, 0.03, 0.05, 0.06, 0.075, 0.10), five NMS IoUs (0.05, 0.10, 0.15, 0.20, 0.30), and selection by maximum fraction of retained candidates with strict mask IoU > 0.50. The winner was confidence **0.10** with NMS IoU **0.20**. Both settings use the same confidence for both prompts, a cap of 150 per stream, and identical mask matching.

| Measurement | Q4 baseline 0.02 / 0.20 | Selected 0.10 / 0.20 |
| --- | ---: | ---: |
| Retained candidates | 36,746 | 12,804 |
| High-IoU candidate fraction | 67.80% | 75.47% |
| Geometry matches after combining streams | 16,109 | 7,295 |
| Image/seed/bank records eligible for AUROC | 1,113 | 602 |
| AUROC on the 602 common eligible records | 62.97% | 66.68% |
| Independent-stream instance micro-F1, inflammatory | 33.64% | 28.34% |
| Independent-stream instance micro-F1, epithelial | 36.68% | 16.49% |

Paired conditional AUROC gained **3.71 percentage points**, while geometry matches dropped **54.71%**. The F1 values pool independent-stream TP, predictions and class GT across seeds, banks and tiles. The union matching used for the conditional AUROC and match totals allows only one prediction to match each GT. These measurements answer different questions and therefore use different denominators.

The threshold raises candidate quality on the retained set and reduces usable coverage. Even on the same eligible images, the retained nuclei can differ. Selection and measurement reuse the same cohort, and the underlying model and reference embeddings are fixed. This scan therefore supports a filtering tradeoff rather than a stable improvement in type classification or an operating policy change. [Full 55-point grid and paired results](evidence/diagnostic_274_mixed_unseen_ref/parameter_tuning/results.json)

## Replay

Run from the project directory using the existing study environment.

```bash
.venv/bin/python diagnostic.py 274_mixed_unseen_ref
.venv/bin/python tune_thresholds.py --confidence 0.001:0.1 --nms 0.05:0.3
```

The second command uses a separate output namespace, preserving the earlier threshold study. The NPZ grid stores seed, bank, tile, type, confidence, NMS and count axes in that order, with labels embedded. The two figures are generated from the measured confidence and GT geometry. Verification independently applied direct per-threshold NMS to 660 cells, then reproduced the maximum fraction and paired AUROC from saved arrays and tile records. The [verification manifest](evidence/diagnostic_274_mixed_unseen_ref/verification.json) records the source and artifact hashes. All seven supplied handoff files were kept unchanged.
