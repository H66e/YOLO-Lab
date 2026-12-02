# Type decisions on unchanged baseline proposals

**A single fitted type offset did not transfer across reference banks.** On 128 reused images, conditional balanced accuracy changed from **53.06% to 50.46%**, a change of **−2.60 percentage points** with a paired descriptive 95% interval of **[−4.16, −1.41]**. All six seed/bank groups declined. The established fusion model and per-type threshold detector remain the operating baseline.

This is a deliberately narrow follow-up to the [joint-calibration failure](../calibration/README.md). The foreground masks, confidence thresholds, NMS outputs and ground-truth correspondence are identical for the two type rules. The measured difference is therefore a type-decision effect within this fixed diagnostic. It is not an instance-detection F1 comparison or an independent generalization test.

## What stayed fixed and what changed

| Component | This experiment |
| --- | --- |
| Segmentation model | Existing lower-rate YOLOE + HyperACE checkpoints, seeds 17 and 31 |
| Prompts | The same three banks, three reference boxes per type |
| Foreground selection | Inflammatory confidence 0.02; epithelial confidence 0.002 |
| Suppression | Existing independent box NMS 0.20, maximum 150 outputs per prompt |
| Analysis proposals | Sorted union of original anchor IDs; original two output lists and membership retained |
| Mask correspondence | One geometry-only, one-to-one assignment at strict mask IoU >0.50, fixed before type scoring |
| Type control | Inflammatory if `inflammatory_logit - epithelial_logit > 0`; epithelial otherwise |
| Only alternative | Replace zero with one fitted scalar `delta` |

Two prompts can emit exactly the same anchor. The union is a shared analysis convention, with no additional suppression. All original detections remain archived; distinct anchors are never merged. A shared anchor has two native prompt memberships, so the original two-stream detector is not treated as a single-label classifier. The zero-offset rule is the explicit binary typing control, while the original threshold detector supplies proposals and retains its original detection metrics.

## The recorded sequence

1. **Register the restricted question.** Commit the [protocol](PROTOCOL.md) before preparing new type results. Reuse the previous 64 fitting, 32 development and 128 evaluation images, explicitly labelling the last partition as a reused-image audit.
2. **Rebuild and freeze proposals.** Reproduce the earlier baseline's exact retained anchor lists and TP/FP/FN counts for all 768 evaluation image/seed/bank records. Freeze candidate identities, two-stream membership, mask matches and raw margins for all three partitions. [Proposal manifest](../evidence/typing/proposals.json)
3. **Fit only one parameter.** For each seed/held-out bank, maximize mean conditional balanced accuracy on the 64 fitting images using the other two banks. Enumerate decision boundaries, with a prespecified tie rule preferring the smallest absolute offset. Freeze all six offsets before evaluating the other partitions. The 32 development images select no further parameter. [Offsets and fitting counts](../evidence/typing/offsets.json)
4. **Read the result without adding a repair.** The 32-image development check declined from 52.57% to 50.62% balanced accuracy, with zero improving groups. Complete the registered 128-image readout with those same offsets. Retain the failure and leave the original detector unchanged. [Results](../evidence/typing/results.json)

No image-model training, additional data download or new GPU inference was needed. All masks and logits come from checksummed existing inference archives. This round fits six scalar values and replays CPU selection/matching.

## Conditional typing results

The denominator for each type recall is **geometrically matched nuclei of that type**, not every annotated nucleus and not every emitted mask. Pool confusion counts over images within each seed/bank; calculate each type recall; average the six groups equally. Balanced accuracy is the mean of the two conditional type recalls.

| Type rule | Inflammatory type recall | Epithelial type recall | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Zero offset | 39.69% | 66.43% | 53.06% |
| One fitted offset | 34.24% | 66.68% | 50.46% |
| Change | −5.45 pp | +0.25 pp | −2.60 pp |

The two class-change intervals, using 97.5% marginal intervals, are **[−9.01, −2.87]** and **[−1.20, +1.60]** points respectively. All intervals use 5,000 paired whole-image draws with the same image multiplicities for both rules and all groups. They describe these reused images and these checkpoints/banks; they do not account for fitting uncertainty, new patients or a population of reference banks. The registered acceptance rule failed.

![Conditional type accuracy with identical proposals and mask assignments](../evidence/typing/type-comparison.png)

The plot is drawn from the result JSON by [typing_figure.py](../typing_figure.py), with [source and output hashes](../evidence/typing/figure.json). It shows conditional typing only.

| Seed / held-out bank | Zero-offset I / E type recall | Fitted-offset I / E type recall | Balanced accuracy change |
| --- | ---: | ---: | ---: |
| 17 / 1 | 97.68 / 7.78 | 99.81 / 0.45 | −2.60 pp |
| 17 / 2 | 8.77 / 95.92 | 0.00 / 100.00 | −2.34 pp |
| 17 / 3 | 4.71 / 99.03 | 0.36 / 99.79 | −1.79 pp |
| 31 / 1 | 97.72 / 9.25 | 99.81 / 0.67 | −3.25 pp |
| 31 / 2 | 9.59 / 93.90 | 0.18 / 100.00 | −1.65 pp |
| 31 / 3 | 19.64 / 92.73 | 5.27 / 99.18 | −3.95 pp |

## Where the baseline's masks enter this diagnosis

Across the six groups and 128 images, the original two streams emitted **30,878 records**, corresponding to **26,595 unique group/image/anchor identities**. Of the latter, 4,283 (16.10%) appeared in both streams. The geometry-only assignment yielded **11,060 matches**. These are repeated evaluations across seeds and reference banks, not 11,060 distinct biological nuclei. Unique proposal counts and all matches are identical under the two type rules.

With type ignored, fixed proposals matched **63.46% of inflammatory** and **62.36% of epithelial** GT instances, averaging groups equally. This describes the available proposals after the fixed baseline selection. It does not increase under the fitted offset. The original detector's inflammatory/epithelial instance F1 stays **29.25/43.51 points**, exactly as in the previous archive.

Among the matched targets, the original prompt memberships were as follows. These percentages pool matched records across groups to describe ambiguity; they are not the equal-group primary metric.

| Matched GT type | Inflammatory stream only | Epithelial stream only | Both streams |
| --- | ---: | ---: | ---: |
| Inflammatory | 13.71% | 54.88% | 31.41% |
| Epithelial | 7.06% | 72.95% | 19.99% |

The same mask can be returned under an incorrect or ambiguous prompt. This motivates inspecting type decisions separately, but assigning types to the matched subset does not resolve unmatched proposals or missing nuclei. The experiment saves type labels for **all** retained unique anchors; ground truth is used for fitting and evaluation, never to compute an individual inference label.

## Reflection and next boundary

**The simpler experiment gives a clearer failure.** The zero-offset rule is heavily inflammatory-biased in bank 1 and epithelial-biased in banks 2 and 3. Offsets learned from the other banks have values −0.7831/−0.8479 for held-out bank 1, and positive values 1.0722 or 0.9945 for banks 2/3. Negative offsets increase inflammatory predictions; positive offsets increase epithelial predictions. In the held-out groups these changes reinforce the existing tendency, approaching one-class predictions.

**A scalar correction learned across banks is not sufficient here.** Its failure on both development and audit images argues against continuing to tune that same offset on the audit set. The result supports a limitation of this transfer rule, not a claim that prompt embeddings contain no useful class information. Candidate sets also differ across banks because the original per-type selection depends on their scores. The within-group method comparison controls those sets exactly; across-bank observations do not isolate reference embedding shifts from proposal-selection effects.

**The new attribution is local and precise.** This round's −2.60-point change comes from the single decision-offset change with frozen geometry and NMS. It does not partition the much larger loss of the previous three-class scorers, which were different algorithms. The earlier AUROC diagnostic also used different images and candidate definitions, so its 0.700 logit-margin AUROC cannot be substituted for the current type accuracy.

I would next inspect the three banks' score differences on a common set of identical masks before proposing another correction. That would separate score variation from bank-dependent selection. I would investigate inflammatory mask-coverage failures in a separate experiment. Neither extension is implemented in this round; the scope remains one changed type-decision factor.

## Replay and verification

Run from `research/pannuke-fusion/` using the existing study environment. All required logits, overlaps and annotations are already committed under `evidence/score-calibration/`; these commands require no checkpoint download or live website.

```bash
.venv/bin/python typing_study.py freeze
.venv/bin/python typing_study.py fit
# The original run committed the frozen offsets before this step.
.venv/bin/python typing_study.py evaluate
.venv/bin/python typing_study.py verify
.venv/bin/python typing_figure.py
```

For an existing checkout of the evidence, `verify` independently rebuilds all **1,344 proposal/matching records**, refits all six offsets using fitting images only, and reproduces every saved type label, confusion count, point estimate and bootstrap interval. It also checks the original source hashes. Tests cover shared-anchor identity, threshold ties and agreement between the cumulative optimizer and exhaustive threshold evaluation. [Verification result](../evidence/typing/verification.json) · [Implementation](../typing_study.py)

The three proposal JSONL files preserve both original streams, unique anchors, membership flags, margins, matched positions/GT indices, GT types, matching IoUs and original detection counts. In label JSONL files, `zero` and `offset` arrays follow the matching proposal record's unique-anchor order. Seeds are 17/31; archive bank indices are zero-based. Score NPZ arrays `zero` and `offset` have axes **group, image, true type, predicted type**, with types inflammatory/epithelial. `native` uses inflammatory-only/epithelial-only/both as its last axis. `geometry` and baseline metric orders are stated in the result JSON. Earlier experiments and the [50-run parameter archive](../candidates/EVALUATION.md) are preserved.
