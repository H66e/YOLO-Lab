# Joint score calibration with a held-out reference bank

The previous study improved mean F1 by adjusting thresholds, while three of six seed/bank groups lost inflammatory F1. The fixed-candidate diagnostic also found a class signal in raw logit differences. This round tests a small supervised scoring model that jointly compares the two prompt responses and background on each anchor.

## New image sets and bank transfer

Retain the same nine paired support tiles and three reference banks, the low-rate HyperACE checkpoints for seeds 17/31, 384-pixel inputs and exact native mask decoding. From fold 1, take 96 previously unused mixed tiles, excluding every prior query and support image by ID and decoded RGB hash. Sort eligible rows by SHA-256 of `calibration-v1/1/{row}`, assigning 64 to fitting and 32 to threshold calibration. From fold 2 take the first 128 eligible previously unused mixed tiles sorted by `calibration-v1/2/{row}`. Exclude all images previously involved in model evaluation by ID and decoded hash. Deduplicate all new selections.

For each seed and each held-out bank, fit using only the other two banks on the 64 fitting tiles. Choose an operating threshold using those same two banks on the 32 calibration tiles. Freeze six models and thresholds per method before scoring any fold-2 query. Report the held-out bank on the same 128 test images. The three bank-transfer folds share images and trained backbone weights.

## Calibrators and controls

The frozen baseline uses the previous per-type confidences 0.02 and 0.002, independent box NMS 0.20 and cap 150 per type.

Fit two multinomial logistic models with background, inflammatory and epithelial outputs. The raw model uses the two pre-sigmoid prompt logits. The augmented model adds each prompt's within-image percentile rank over the 3,024 anchors, with midranks for ties and values in [0,1]. Standardize features using fitting examples only. The rank features expose relative within-image evidence even when prompt score offsets change.

For fitting only, assign an anchor to its highest-IoU target if IoU > 0.50. Anchors whose maximum target IoU is <=0.10 are background; omit intermediate anchors. Keep all positives and at most 256 background anchors per image/bank selected by NumPy seed 20261206 in fixed loop order. Other PanNuke types belong to the background for this two-target task. Give the three output classes equal total loss weight. Minimize weighted cross-entropy plus 0.001/2 times squared coefficients, excluding intercepts, with L-BFGS (maximum 300 iterations, gradient tolerance 1e-7). Log convergence and the training objective.

At inference use only image features and reference scores. Score each anchor by max(P(inflammatory), P(epithelial)), assign it to the larger type probability, apply one class-agnostic box NMS at 0.20 with a 300-anchor cap and a 150-anchor per-type cap. Retain scores above a shared threshold. This combines score calibration with joint suppression. Both learned variants share this inference rule. Select the threshold from {0.10,0.20,0.35,0.50,0.65} on the 32 calibration tiles by the minimum of the four changes relative to the frozen baseline (each type's recall and F1), averaged over its two fitting banks. Break ties by mean F1, then higher threshold. Proceed with the best choice even if it fails to improve all four.

## Readout

Evaluate masks at strict IoU >0.50 with the existing per-prompt one-to-one matching against the union of the two target types. Report precision, recall, F1, prediction counts and every seed/bank result, averaging six group metrics equally. Compare both learned methods to the frozen baseline, and compare rank-augmented with raw calibration directly. On 5,000 paired whole-image bootstrap draws, seed 20261207, report 98.75% marginal intervals for four recall/F1 differences against baseline and 95% intervals for macro F1 differences between the two learned methods. Interpret these as conditional on these models/banks, with tile-level independence only.

Preserve negative results. The held-out-bank protocol checks transfer of the scoring model, and fold-2 images supply an unscored image cohort for this round. It is a two-type segmentation experiment with additional supervised calibration. It does not measure clinical performance or establish novelty. Register data, fits, learned coefficients, thresholds and exact predicted anchor IDs before writing conclusions.
