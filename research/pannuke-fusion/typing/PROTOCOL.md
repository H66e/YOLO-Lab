# Fixed proposals, one change in type assignment

The previous joint scorers changed both foreground selection and cross-type suppression. This round narrows the question to type decisions on proposals produced by the existing fusion model and per-type threshold baseline. It is an exploratory reanalysis of images already used in the score-calibration study, not a fresh generalization test.

## Freeze the proposal generator

Reuse the checked `evidence/score-calibration/` archives, lower-rate HyperACE checkpoints (seeds 17 and 31), three three-shot reference banks and existing 64 fitting / 32 calibration / 128 evaluation image partitions. Keep inflammatory/epithelial confidences 0.02/0.002, independent per-prompt box NMS IoU 0.20 and cap 150 per prompt. Reproduce the baseline's exact retained anchor IDs and its original detection counts before any type comparison. All earlier experiment files remain unchanged.

Archive both original output lists. For conditional type analysis, take their sorted union of anchor IDs, so a mask emitted under both prompts is one analysis object. Preserve two membership flags recording which original streams emitted it. This is an analysis convention shared by both type rules, not another NMS or a claim that the original detector emitted fewer predictions. Other overlapping anchors remain separate. Match that union once, using mask geometry alone, to the union of the two annotated types with the existing maximum-cardinality-then-IoU one-to-one algorithm and strict IoU >0.50. Freeze this correspondence for every type rule. Ascending anchor ID and archived annotation order determine equal-geometry tie order.

Report unmatched proposals and unmatched GT separately. Type metrics condition on matched target nuclei; they exclude unmatched predictions and do not represent end-to-end instance F1. Also tabulate original stream membership for matched targets (inflammatory-only, epithelial-only, both). The two-stream detector has no unique native type on a shared anchor, so its original per-type detection results are a distinct reference, not a binary type classifier.

## The single changed factor

On every retained unique anchor compute `d = inflammatory_logit - epithelial_logit` in float64. The zero-offset control predicts inflammatory if `d > 0`, otherwise epithelial. The only alternative predicts inflammatory if `d > delta`, otherwise epithelial. Neither rule adds, removes, reorders or suppresses proposals, nor changes geometry or matching. Save both rules' labels for all retained anchors, including unmatched ones; evaluation labels are used only for fitting and scoring.

Fit one scalar delta per seed/held-out bank, using the 64 fitting images and only the other two reference banks. Maximize the mean of those banks' conditional balanced accuracies, where each bank averages the two class recalls equally. Enumerate zero, a value just below the smallest observed margin, midpoints between successive distinct margins, and the largest margin. Treat objective differences <=1e-12 as ties; choose smallest absolute delta, then smaller delta. Require both classes to be represented in each fitting bank. This is the only fitted parameter. There are six fits. No ranks, learned feature weights, negative sampling, background classifier, confidence retuning or new NMS.

Freeze the six offsets and source/code hashes before evaluating the remaining partitions. The 32-image partition is a development check without further parameter selection. Evaluate both rules only with each fit's held-out reference bank on the reused 128-image partition. Do not modify the rule or add another variant after reading these outcomes.

## Readout and interpretation

Primary endpoint: six-group mean change in conditional balanced accuracy, computed by pooling confusion counts over images within each group and then averaging groups equally. Secondary endpoints: the two conditional type recalls, confusion matrices, fixed proposal/matching counts and original-stream ambiguity. Report every seed/bank group and the unchanged original detector precision/recall/F1 as context. Do not compare these conditional type recalls directly with detection recall.

Use 5,000 paired whole-image bootstrap draws, NumPy seed 20261208, with the same draw multiplicities for both rules and all groups. Report a 95% interval for the primary difference and 97.5% marginal intervals for the two type-recall differences. These are descriptive intervals on reused images, conditional on these weights/banks and tile-level resampling. Accept the offset as a promising follow-up only if the primary lower bound is >0, both mean class changes are >=0 and all six groups improve balanced accuracy. Otherwise retain the zero-offset rule as the diagnostic control and preserve the failure. The established detector baseline remains the operating pipeline in either case.

A positive conditional result would support further testing of type assignment, not claim improved detection or clinical utility. A negative result would bound this particular one-parameter correction; it would not establish that all prompt information is useless. Preserve exact anchors, matches, fitted offsets, per-image counts and programmatically generated plots.
