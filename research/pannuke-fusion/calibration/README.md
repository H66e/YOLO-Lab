# Joint score calibration did not transfer well enough

On **128 previously unevaluated mixed tiles**, all three learned scoring variants reduced both types' F1 relative to the frozen per-type threshold policy. None improved both classes' recall and F1 in any of the six seed/reference-bank groups. We retain the threshold policy as the working baseline. The new scorers are experimental comparisons, with their failures preserved.

## Question and progressive changes

The previous candidate audit suggested that the difference between raw prompt logits carried more type information than the difference between sigmoid probabilities. Threshold tuning improved average performance but remained sensitive to the reference bank. I wanted to test whether a small supervised scoring layer could make this signal usable on new images and a reference bank excluded from scoring-model fitting.

1. **Register the transfer test.** Keep the frozen, lower-rate HyperACE heads for seeds 17 and 31 and the same three unseen-reference banks. Select new images by deterministic hashes after excluding every previous query/support by ID and decoded RGB hash. Use 64 fold-1 images for fitting and another 32 for choosing thresholds; reserve 128 fold-2 images for evaluation. [Original protocol](PROTOCOL.md) · [Exact split](../evidence/score-calibration/split.json)
2. **Fit raw and rank-augmented scoring models.** Fit background/inflammatory/epithelial logistic scorers using either two raw prompt logits or those logits plus two within-image percentile ranks. For each seed and held-out reference bank, fit and choose thresholds using only the other two banks. Scores are class-balanced training outputs; they should not be interpreted as calibrated population probabilities. [Implementation](../calibrate_scores.py)
3. **React to a development failure before opening test predictions.** Both initial variants lost substantial precision on the 32-image calibration set. Add a matched comparison that replaces half of the uniformly sampled background examples with high-scoring background anchors. Register this change separately, retain the original variants and freeze all 18 scoring models and thresholds before test inference. [Development observations and addendum](DEVELOPMENT.md) · [Frozen fits](../evidence/score-calibration/fits.json)
4. **Evaluate, then audit the negative result.** Evaluate the held-out bank on the same 128 images for each fit. After scoring, replay the archived anchor IDs and divide errors into wrong target type, unmatched good masks and outputs lacking a target match above 0.50 IoU. This last decomposition is post hoc and did not change any model or threshold. [Primary results](../evidence/score-calibration/results.json) · [Error decomposition](../evidence/score-calibration/audit.json)

The scoring-model bank holdout is distinct from retraining the segmentation network. Its original weights were trained earlier on other support banks. The three transfer folds reuse the same query images and checkpoints. The final set contains **847 inflammatory and 2,094 epithelial nuclei**. All 128 tiles contain both types.

## Measured outcome

| Method | Inflammatory precision / recall / F1 | Epithelial precision / recall / F1 | Groups improving all four recall/F1 endpoints |
| --- | ---: | ---: | ---: |
| Frozen thresholds, independent NMS | 26.56 / 37.76 / 29.25 | 33.81 / 62.20 / 43.51 | Reference |
| Raw logits, joint NMS | 3.29 / 34.34 / 5.23 | 14.75 / 39.53 / 19.58 | 0 / 6 |
| Logits + within-image ranks, joint NMS | 5.77 / 33.71 / 9.31 | 14.28 / 38.08 / 19.33 | 0 / 6 |
| Ranks + hard negatives, joint NMS | 2.76 / 38.78 / 5.14 | 9.15 / 31.92 / 14.02 | 0 / 6 |

Values are percentages. Pool TP/FP/FN over images within each type/seed/bank, calculate metrics, then average the six groups equally. The baseline uses inflammatory/epithelial confidences 0.02/0.002, NMS 0.20 and a 150-mask cap per type. Learned variants assign each anchor to one of the two target types using its larger target probability and run class-agnostic NMS 0.20, with a 300-mask global cap and 150-mask per-type cap. Thresholds were chosen from 0.10/0.20/0.35/0.50/0.65 on the calibration images. Predictions with scores equal to the cutoff are excluded. Mask matching is one-to-one against the union of the two target types, with strict IoU > 0.50; matching the wrong type is an FP for the requested type.

Adding ranks to raw-logit calibration changed macro F1 by **+1.92 points**, paired 95% interval **[+0.40, +3.27]**. Adding hard negatives to the rank model changed it by **−4.74 points**, descriptive 95% interval **[−5.39, −4.11]**. These relative comparisons do not establish an improvement over the baseline. For the rank model versus baseline, inflammatory/epithelial F1 fell **19.94/24.17 points**, with 98.75% intervals **[−26.22, −12.78] / [−28.55, −19.39]**. The original four-endpoint comparisons use 5,000 paired whole-image bootstrap draws. The intervals condition on these models and banks; they do not estimate variation over unseen patients or a population of reference banks.

![Held-out class metrics, every bank transfer and error decomposition](../evidence/score-calibration/comparison.png)

The figure is generated by [calibration_figure.py](../calibration_figure.py) from the committed result and audit JSON. [Figure source hashes](../evidence/score-calibration/figure.json)

| Seed / held-out bank | Baseline I / E F1 | Raw I / E F1 | Rank I / E F1 | Hard-negative I / E F1 |
| --- | ---: | ---: | ---: | ---: |
| 17 / 1 | 33.21 / 42.64 | 9.31 / 0.09 | 13.05 / 5.94 | 8.29 / 4.03 |
| 17 / 2 | 18.05 / 44.48 | 4.96 / 28.84 | 3.41 / 19.66 | 3.29 / 16.20 |
| 17 / 3 | 32.05 / 41.75 | 3.43 / 25.16 | 22.25 / 22.75 | 6.58 / 15.61 |
| 31 / 1 | 32.97 / 44.50 | 9.26 / 1.30 | 12.05 / 7.19 | 6.81 / 4.03 |
| 31 / 2 | 25.98 / 44.23 | 1.38 / 38.69 | 2.12 / 37.83 | 2.36 / 23.55 |
| 31 / 3 | 33.25 / 43.44 | 3.06 / 23.42 | 3.00 / 22.64 | 3.54 / 20.69 |

## What I would change in the next hypothesis

**A useful ranking signal did not supply a reliable foreground detector.** Mean output count rose from 40.21 masks/image for the baseline to 112.97, 100.85 and 154.81 for raw, rank and hard-negative scoring. Among those outputs, 49.07%, 85.02%, 85.69% and 91.08% respectively had no target mask IoU above 0.50. That bucket includes localization failures, other nucleus types and empty background; these two-type archives cannot separate them. Mis-typing alone therefore does not describe the observed failure.

**Background sampling was not a sufficient repair.** Replacing half of the random negatives with high-scoring negatives made the held-out result worse. Possible contributors include class-balanced loss changing the class prior, a linear model's limited representation, and reference-specific offsets surviving the added ranks. The current comparison does not isolate which is responsible. The parameter-selection objective also favored low thresholds when all choices failed the four-gain criterion. A promising relative rank improvement is too small to justify replacing the detector's original foreground gate.

**Candidate geometry was less transferable than the earlier cohort suggested.** Before score filtering, the new images had mean candidate coverage of **74.50% inflammatory / 89.21% epithelial**, compared with **88.71% / 88.65%** on the older 274-image cohort. These are different image sets, so the difference is descriptive rather than a causal model comparison. Nevertheless, a score-only method cannot recover nuclei absent from all candidate masks. I would check inflammatory mask coverage by nucleus size and tissue before spending more runs solely on score calibration.

The next candidate method should keep foreground detection and type assignment separately inspectable. A useful controlled experiment would preserve the original foreground proposals, learn a type selector on matched nuclei, and explicitly compare independent versus joint NMS. This round changes both scoring and suppression relative to baseline, so it cannot assign the full performance drop to the scorer. Any next method needs a new reserved image set or a clearly labelled development reuse; these 128 images are now part of the experiment history.

## Replay and evidence

Run from `research/pannuke-fusion/` with its environment. Reuse the verified dataset shards and fitted checkpoints described in the [parent reproduction instructions](../README.md#reproduction).

```bash
.venv/bin/python calibration_study.py prepare
.venv/bin/python calibration_study.py development
.venv/bin/python calibrate_scores.py fit
# Freeze fits.json before proceeding to test inference.
.venv/bin/python calibration_study.py test
.venv/bin/python calibrate_scores.py evaluate
.venv/bin/python calibration_audit.py
.venv/bin/python calibration_figure.py
```

The last three commands replay the committed archives on CPU without model downloads or H&E images. `test` checks the frozen-fit hash and development manifest before inference; `evaluate` checks the same fit hash against test provenance. Source Parquet hashes, prior image exclusions, decoded RGB hashes, annotation hashes, checkpoint hashes and learned coefficients are retained. Unit tests cover tied ranks, sampling exclusion, class competition and wrong-type matching. The baseline matches the existing dashboard engine in 24 independently checked image/seed/bank combinations. Full archived-anchor replay reproduced **3,072 method/seed/bank/image records** exactly.

| Artifact | Meaning |
| --- | --- |
| `development-{17,31}.npz`, `test-{17,31}.npz` | Image IDs, all 3,024 boxes at 384 coordinates, raw logits `[image, anchor, bank, type]`, native-mask areas and GT intersections |
| `truth.jsonl.gz` | `[tile, [[PanNuke type ID, compressed COCO RLE], ...]]`, preserving GT order |
| `fits.json` | 18 fits, standardization, coefficients, sampled class counts, optimizer convergence and all threshold-selection values |
| `predictions.jsonl.gz` | `[method, seed, zero-based bank, tile, [inflammatory anchor IDs, epithelial anchor IDs]]` |
| `tile_scores.npz` | Counts in `[group, image, type, TP/FP/FN]` order, groups ordered 17/1–3 then 31/1–3 |
| `results.json`, `audit.json` | Per-group metrics, contrasts, source hashes and post-hoc error buckets |

The [parameter-history archive and command-line evaluator](../candidates/EVALUATION.md) retain the former web interface's 50 complete runs and the 274-image threshold workflow. The website has been removed. This experiment adds supervision from 64 fitting images and 32 calibration images and still covers only two types from one dataset and one fold rotation. It supports a negative transfer finding for these scoring designs, not a general rejection of learned prompt calibration.
