# Stage C FiLM comparison

The revised [handoff](claude_with_codex.md) explicitly reopened Stage C after the recorded Stage B and D experiments. All **eight Stage C runs** completed. The two comparisons eligible to pass the gate changed probability-margin AUROC by **−0.80** and **−0.62 percentage points**. Both missed the +3-point requirement. The recorded Stage D comparison satisfies the fallback and was replayed. The route ends at **C → D → stop**. Stage E's full fold-3 evaluation remains unopened.

## Training and measurement

The four arms share the original training split, seeds 17 and 31, 40 epochs, 384-pixel inputs and the OneCycle schedule from the [protocol](prompt-conditioning-PROTOCOL.md). Every run completed 880 updates. The query and reference schedules matched within each seed. The conditioned arms all used the same prompt dropout decisions, which disabled conditioning on 183 of 880 steps for seed 17 and 175 of 880 for seed 31. Active FiLM paths learned nonzero residual gates and final scale and shift projection weights. [Training audit and checkpoint hashes](evidence/prompt-conditioning/stage-c/training-audit.json)

Validation follows the revised handoff's section 4.6 and disables FiLM at inference through `fusion(features, None)`. The learned convolutional or HyperACE residual remains active. The combined arm also keeps the separate channel-bias hook active. Thus this comparison measures the effect of training with FiLM under a bypassed inference policy. The experiment leaves the effect of fully active FiLM at inference unresolved.

The evaluation uses the specified **128 previously evaluated fold-2 mixed tiles** with three three-shot reference groups. For each eligible tile, AUROC ranks geometrically matched nuclei by their inflammatory-minus-epithelial probability margin. The detector also uses separate 0.02/0.002 confidence thresholds and independent box NMS at 0.20. Pair contrasts use 123 eligible common tiles in every seed/bank stratum and 5,000 paired whole-image bootstrap draws.

## Results

| Arm | Added trainable parameters | Probability-margin AUROC | Logit-margin AUROC | Inflammatory / epithelial F1 | Inflammatory / epithelial PQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOE head | 0 | 61.87% | 72.46% | 32.57% / 43.90% | 25.09% / 33.18% |
| FiLM-only adapter | 187,683 | 61.08% | 71.74% | 32.47% / 43.84% | 25.08% / 33.21% |
| HyperACE + FiLM | 219,715 | 61.25% | 71.79% | 32.00% / 43.88% | 24.75% / 33.26% |
| HyperACE + FiLM + bias | 482,628 | 61.37% | 71.70% | 32.14% / 43.85% | 24.87% / 33.19% |

Added parameter counts exclude the existing YOLOE head. The supplied FiLM-only design contains more parameters than estimated in the handoff. The full results preserve the six seed/bank readouts and each interval. [Results JSON](evidence/prompt-conditioning/stage-c/results.json)

| Contrast | Probability-margin AUROC change | 95% paired interval |
| --- | ---: | ---: |
| FiLM-only minus head | −0.80 pp | [−1.71, +0.07] |
| HyperACE + FiLM minus head | −0.62 pp | [−1.62, +0.44] |
| HyperACE + FiLM + bias minus head | −0.51 pp | [−1.61, +0.75] |
| HyperACE + FiLM minus FiLM-only | +0.17 pp | [−0.71, +1.09] |
| HyperACE + FiLM + bias minus HyperACE + FiLM | +0.12 pp | [−0.56, +0.79] |

![Paired Stage C AUROC contrasts plotted from evaluation data](evidence/prompt-conditioning/stage-c/stage-contrasts.png)

The two eligible comparisons both failed the improvement gate. The combined arm's small increase over HyperACE + FiLM also has an interval spanning zero. Different arms change the residual architecture alongside conditioning, so the between-arm contrasts measure the whole specified alternatives. The shared fold-2 cohort was already explored and the intervals condition on these tiles and reference groups.

## Stage D fallback and baseline check

The unchanged Stage D comparison used a frozen head+bias control and an arm that trains the final neck block and SAVPE. All four saved checkpoint hashes were verified. CPU replay reproduced **56.98% versus 55.72%** probability-margin AUROC (−1.26 pp, paired 95% interval [−2.69, +0.26]). The prior D training already covers this comparison and was reused.

The handoff also flagged the frozen head+bias baseline dropping from 61.92% in B to 56.98% in D. The drop is 4.94 points when comparing the separately averaged scores, or **−5.05 points** on the common eligible tiles (95% interval [−7.91, −2.00]). Reference bank 1 fell in both seeds, while banks 2 and 3 rose. D uses one tenth of B's peak learning rates and selected earlier checkpoints (epochs 8/14 versus 40/40). Both settings changed together, so these records cannot attribute the cross-stage difference to either setting alone. The paired within-D comparison controls for the D training policy. [Route and baseline audit](evidence/prompt-conditioning/stage-c/route-audit.json)

## Reproduce

Run from the repository root with the existing study environment and materialized assets.

```bash
python3 tools/lab.py run pannuke-fusion prompt-stages c fit
python3 tools/lab.py run pannuke-fusion prompt-stages c evaluate
python3 tools/lab.py run pannuke-fusion prompt-stages c replay
python3 tools/lab.py run pannuke-fusion prompt-stages d replay
python3 tools/lab.py run pannuke-fusion prompt-stage-figure --stage-c
```

Local Stage C weights live under `runs/prompt-conditioning/stage-c/`, leaving the legacy checkpoint namespace available for older studies. The eight gzip validation streams contain paired logits on geometry-selected anchors and retained instance masks as COCO RLE. CPU replay verifies the stream hashes, reconstructs per-tile AUC and recomputes TP/FP/FN and matched mask IoU from the archived masks. It then reproduces the bootstrap intervals and decision from the per-tile rows. The [figure manifest](evidence/prompt-conditioning/stage-c/figure.json) links the plotted image to its source results.
