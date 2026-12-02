# Confidence and NMS tuning on the existing mixed-tile cohort

The dashboard contains 24 existing records, including the user's exported run 056a57134e7125b5. They cover different evaluation IoUs and chiefly one seed/bank. Replay their recorded values first. Main comparisons use strict mask IoU > 0.50 and a 150-instance cap, with the frozen low-rate HyperACE checkpoints, both seeds, all three unseen banks and three reference boxes per type.

## Selection before audit

Rank the 274 tile IDs by SHA-256 of `threshold-round-v1/{id}`. The first 137 are used for parameter selection and the rest for an internal audit. Both parts have been inspected in earlier experiments. This split limits this round's parameter selection to one half and measures transfer to the other half within an already explored cohort.

Search confidence {0.001, 0.002, 0.005, 0.009, 0.01, 0.02, 0.03, 0.05, 0.06, 0.075, 0.1} and box NMS IoU {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}. Scores, mask matching, frozen weights and references stay fixed. Baseline is confidence 0.05 and NMS 0.50.

Compare two policies. The first uses one confidence and one NMS threshold for both types. The second uses a confidence per type with a shared NMS threshold. Each policy uses the same thresholds across seeds and reference banks. Reuse the dashboard's NMS and joint one-to-one matching against both types.

For each configuration, pool TP, prediction counts and GT within each class, then average recall and F1 equally over the six seed/bank groups. Choose the configuration that maximizes the smallest of the four gains over baseline (inflammatory recall, inflammatory F1, epithelial recall, epithelial F1). Break ties by mean F1, then higher confidence thresholds, then lower NMS IoU. Record whether all four selection gains are strictly positive. Freeze both choices before scoring the audit half. Keep failed comparisons.

## Outcomes

Report selection, audit and full-cohort metrics for baseline, both frozen policies, and the user's confidence 0.01/NMS 0.20 pair at matching IoU 0.50. Also retain the literal supplied export at matching IoU 0.11 as context. Record gains for every seed/bank. On the audit half, compute 5,000 paired tile-bootstrap draws with seed 20261205, averaging six groups equally after pooling counts. Report marginal 98.75% percentile intervals for the four gains of each policy, a Bonferroni adjustment across its four endpoints. Intervals are conditional on the selected policy, models and banks. Claims about jointly improving all four require positive audit gains and lower endpoints. Count how many of the six groups improve all four.

Save per-tile counts, the selection decision, original-experiment provenance, result tables and programmatically drawn figures. Add reproducible presets and independent confidence controls to the dashboard if the class-specific policy is evaluated.
