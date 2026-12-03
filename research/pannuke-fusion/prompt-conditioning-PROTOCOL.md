# Prompt-conditioning stage execution

The [handoff](claude_with_codex.md) defines the A → B → C/D → E route. This study uses that architecture and schedule. The earlier loss-only proposal and all earlier evidence remain separate.

| Stage | Gate or action |
| --- | --- |
| A | Exact identity before training and two finite smoke epochs |
| B | Train head, head+bias, and hyperace+bias at both seeds, with FiLM off |
| C | Open only if the B bias-minus-head probability-margin AUROC improves by at least 1 point and has a positive paired 95% lower bound |
| D | Open if B's point improvement is below 1 point, or if no C arm reaches 0.60. For a B-triggered D, pair head+bias with the same arm plus the specified neck/SAVPE unfreezing, using identical D settings |
| E | Require passing B and C gates, and completion of any required D work. Prepare separate calibration for each eligible run before opening full fold 3 |

For B/C/D decisions, reuse the previous 128 fold-2 mixed tiles and three reference banks absent from training. These tiles have already been analysed and are development data. The fold-3 full-cohort analysis is reserved for E. Previously evaluated fold-3 tiles do not supply independent confirmation.

For each image, seed, and bank, match anchors to GT by geometry at strict mask IoU >0.50. In the FiLM arms use the maximum geometry overlap of the two prompt-specific masks at that anchor. Measure within-tile AUROC of inflammatory-minus-epithelial head probabilities, with raw logit margin as a secondary diagnostic. An eligible tile has a match of each type. Use common eligible tiles per paired seed/bank contrast, averaging equal-weight seed/bank strata. Bootstrap 5,000 image draws with shared image indices. The handoff's pooled AUROC pseudocode and comparison of each candidate's own-class confidence would not calculate within-tile discrimination.

Stage B/C use the low-rate pilot base learning rate 0.0001, 40 epochs, batch of eight tiles, 5-epoch warmup fraction, OneCycleLR with a cosine decay phase, and the handoff LR multipliers. The OneCycle length includes each partial final batch. Prompt dropout disables the new conditioning for a complete training batch with probability 0.20 using an independent random stream. The original YOLOE prompt remains supplied. Training uses the original 174 queries and banks. Inference uses three-shot, one prompt per feature view for conditioned paths, so the same path can act during evaluation. Geometry is shared across views when FiLM is off. Report fixed-policy class F1 and PQ using .02/.002 and independent box NMS .20 beside the AUROC. Stage D uses the handoff LR maxima and selects its checkpoint by within-tile AUROC on the development set with a prespecified patience of five epochs. A sub-threshold result activates the documented branch but does not establish the location of the bottleneck.

The implementation corrects several handoff snippets: hook the individual cv3 towers, initialize just the bias gate to zero so it receives a gradient, keep a live residual projection in FiLM-only, and compute actual parameter counts. The original checkpoint format stays loadable with the legacy adapter. The starting identity test is exact for decoded outputs and prototype tensors. A/C prompt conditioning is enabled only by explicit selection.

## Revised Stage C instruction

The revised [handoff, section 4](claude_with_codex.md#4-stage-cfilm-完整测试-codex-执行指令) explicitly schedules C after the recorded B and D runs. The earlier gate and decisions remain part of the historical record. The revised Stage C takes precedence for the follow-up.

- Train `head`, `film`, `hyperace+film`, and `hyperace+film+bias` at both seeds using the Stage C section 4.3 schedule. Retrain the C head controls. Preserve the original `runs/lower-lr` checkpoint namespace by writing stage-local weights under `runs/prompt-conditioning/stage-c/`.
- Evaluate on the specified 128 fold-2 tiles (manifest SHA-256 `be910c58a84daac7777f67712ccc4f72e23c9e4b06e74ac0cc6cc7dbd1f4e08d`) and three banks. Apply the handoff's section 4.6 inference setting `fusion(features, None)`. That disables prompt FiLM modulation for all validation rows while retaining the learned residual and applying the separate bias hook where specified. The contrast measures the effect of FiLM training under this inference setting. It does not isolate the effect of active FiLM at inference.
- Either `film` versus `head` or `hyperace+film` versus `head` passes at a change of at least +3 percentage points with a positive paired 95% lower bound. The combined arm is supplementary for the pass gate. When all FiLM arms are below +3 points the route is D. If the threshold is reached without the required positive interval or an eligible arm, record an inconclusive gate. If C passes and the best AUROC is at least 0.60, the revised route is E. The recorded D comparison can be replayed when the D condition recurs with the same model and training protocol.
- The existing study entry point implements the Stage C recipe without changing legacy `experiment.py fit` semantics. Save train histories, checkpoint hashes, validation RLE masks, matched anchor IDs, paired logits, branch decisions and per-group metrics under Stage C. The gzip validation streams allow CPU verification of AUROC and detection counts.
