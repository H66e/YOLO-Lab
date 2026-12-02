# Fixed candidates on the 274 mixed PanNuke tiles

The previous swap test kept only masks surviving each prompt's threshold and NMS. Its equal-count check could evaluate only those survivors. This diagnostic asks two separate questions. Does a geometrically suitable mask exist anywhere in the raw predictions? On suitable masks, does changing the reference give higher relative scores to the correct type?

## Freeze the comparison

Use the archived 274 tiles, original mask order, three unseen paired banks, low-rate checkpoints and seeds 17 and 31 from the [reference-switch study](../switch/PROTOCOL.md). HyperACE with three references per type is primary. The native YOLOE head is a control. Keep the existing input and mask decoder. Each head emits 48² + 24² + 12² = 3,024 indexed candidates on a 384-pixel input. Carry **every** candidate through native mask decoding at 256 × 256 before any confidence threshold, top-K selection or NMS. A candidate ID is its flattened pyramid location, shared across prompts within the same fit and tile. Check that exchanging prompt rows leaves boxes, mask coefficients and prototypes unchanged and permutes score rows on every batch. Never compare candidate IDs between different fitted checkpoints.

## Geometry

For each ground-truth nucleus of each type compute its best mask IoU over all candidates. Report the fraction with best IoU strictly above 0.50 (primary) and 0.75 (sensitivity). Trace coverage at 0.50 through the frozen own-prompt confidence cutoff (>0.05) and the archived final own-prompt masks after NMS and the detection cap. Use the same any-match definition at all three stages. This measures attainable geometric coverage, including duplicate or low-confidence candidates. It does not penalize false positives.

## Scores on the same candidate

For the ranking test select representatives using only the IoU matrix. Match candidates to the union of both annotated types one-to-one at IoU > 0.50, first maximizing match count and then summed IoU. All references score exactly the same representatives. For each bank use the inflammatory score minus the epithelial score on each representative. The primary score is the difference of the deployed sigmoid probabilities. Also report pre-sigmoid logit differences and the fraction of each type whose own prompt outscores the opposite prompt (half credit for ties).

Compute AUROC **within each tile** with at least one represented nucleus of each type. It is the fraction of inflammatory–epithelial pairs whose score differences have the expected order, with half credit for ties. Average eligible tile AUCs equally within each seed and bank, then average seeds and banks equally. Record eligible counts, per-seed and per-bank results. For the primary mean AUC and the two coverage rates, use 5,000 whole-tile bootstrap draws, common draws across fits/banks, NumPy seed 20261204 and 95% percentile intervals. Look for a lower AUC endpoint above 0.5 and estimates above 0.5 in each seed/bank combination before describing the ordering as consistent. Report magnitudes regardless of the decision.

Freeze this protocol before measuring the cohort. Save geometric overlap evidence, candidate IDs, both prompt scores and per-nucleus assignments for CPU replay. Ground truth identifies the best achievable masks for diagnosis. It is unavailable when deploying the model. This is further analysis of the same images and reference banks.
