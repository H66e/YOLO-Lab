# Prompt conditioning stage results

This report records the original A → B → D route. The revised handoff later opened Stage C, with its results and final gate recorded in the [Stage C follow-up](prompt-conditioning-STAGE-C.md).

The [handoff](claude_with_codex.md) defines an initial identity check, a direct bias test, two conditional branches and a gated full-cohort evaluation. The executed route is **A → B → D**. The [execution protocol](prompt-conditioning-PROTOCOL.md) records the development cohort, scoring definition and stage gates.

| Stage | Status |
| --- | --- |
| A | Exact initial output identity and two finite smoke epochs verified |
| B | Six full runs completed. The bias-only contrast missed the +1 point gate |
| C | The Stage B result did not activate the FiLM comparison |
| D | Four early-stopped runs completed. The primary AUROC declined with unfreezing |
| E | The prerequisite Stage B gate failed. The full fold-3 cohort was not opened |

## Stage A

The HyperACE–FiLM branch produced identical initial decoded outputs and mask prototypes to the unmodified head on the identity check. The smoke run completed two finite epochs. The [record](evidence/prompt-conditioning/stage-a/smoke.json) is separate from the historical pilot's smoke result.

## Stage B

Each arm trained for 40 epochs at seeds 17 and 31 using the same 174 images, input pairs and reference selection sequence within each seed. FiLM was disabled. All bias runs had nonzero first-step gate gradients and the trained gate moved away from zero.

| Arm | Within-tile probability-margin AUROC | Logit-margin AUROC | Inflammatory / epithelial instance F1 |
| --- | ---: | ---: | ---: |
| YOLOE head | 61.73% | 72.37% | 32.54% / 43.90% |
| Head + prompt bias | 61.92% | 72.46% | 32.74% / 43.76% |
| Head + HyperACE + prompt bias | 61.20% | 71.33% | 31.91% / 43.46% |

The registered head+bias minus head contrast was **+0.19 points** with paired 95% interval **[−0.08, +0.48]**, from 123 eligible paired tiles per seed/bank out of the 128 mixed tiles. The point gain was below one point and the interval included zero. The gain also did not extend to both types' instance F1. This triggered Stage D. These scores are on a reused development cohort, and the two training seeds and three reference banks share the same tiles. [Per-group estimates and intervals](evidence/prompt-conditioning/stage-b/results.json)

For the pinned YOLOE head, the evaluation-time batch normalization is affine and the subsequent prompt score is a scaled dot product. A prompt-dependent channel offset contributes a spatially constant Logit offset within a feature scale. It can alter scores between prompts or scales, and training can still change the head's features. This limited direct effect is a plausible explanation for the small net improvement. The Stage B result alone does not locate a frozen-neck bottleneck.

The handoff estimated the bias branch at under 10K parameters, but its specified 512 → 256 → 512 MLP and gate contain **262,913 parameters**, shared across the three feature scales. Each cv3 child tower received the same bias module. The residual starts at exact zero through the gate, while the projection uses ordinary initialization so the gate can train. The OneCycle length includes the partial final batch.

## Stage D

Both arms use the same head+bias architecture. The experimental arm trains the last neck block (layer 21, consumed by the YOLOE head) and SAVPE at the handoff's learning rates. The matched control keeps those blocks frozen. Before training, the differentiable prompt path matched the original embeddings within 1.87 × 10⁻⁷ and both trainable modules received gradients. During training, nonzero gradients reached both modules in each unfrozen run.

The 32 previously used mixed images from the score-calibration development partition control early stopping (patience five). The best epochs were 8 and 14 for the frozen control and 8 and 9 for the unfrozen arm, in seed order 17/31. The reported comparison is of checkpoints chosen by the shared early-stopping policy. Its evaluation uses the 128 fold-2 tiles used in Stage B.

| Arm | Within-tile probability-margin AUROC | Logit-margin AUROC | Inflammatory / epithelial instance F1 |
| --- | ---: | ---: | ---: |
| Head + bias, frozen neck and SAVPE | 56.98% | 68.46% | 32.81% / 43.56% |
| Head + bias, last neck block and SAVPE trainable | 55.72% | 68.47% | 33.17% / 43.68% |

The primary change was **−1.26 points**, paired 95% interval **[−2.69, +0.26]**. Five of six seed/bank groups declined, with 122 eligible paired tiles in each group. The logit-margin change was **+0.01 points** with paired 95% interval **[−0.66, +0.67]**. The small F1 increases coexist with worse probability-margin ranking. D used a distinct learning-rate and checkpoint-selection policy, so its absolute scores should be compared within D. [Per-group estimates and intervals](evidence/prompt-conditioning/stage-d/results.json)

![Paired changes in within-tile AUROC for Stages B and D](evidence/prompt-conditioning/stage-contrasts.png)

The chart is generated from the two result JSON files by [prompt_stage_figure.py](prompt_stage_figure.py). The [figure manifest](evidence/prompt-conditioning/figure.json) records their SHA-256 hashes.

The unfreezing contrast gives no positive evidence that training these two blocks under this policy solves the type-selection problem. It also cannot separate the contributions of the neck and SAVPE, which changed together as specified for D. Stage C had no authorization from the B gate, and the full fold-3 test in E remains unopened. The existing detector remains the working baseline.

## Replay

From the repository root, use the existing study environment and materialized data.

```bash
python3 tools/lab.py run pannuke-fusion prompt-stages a
python3 tools/lab.py run pannuke-fusion prompt-stages b fit
python3 tools/lab.py run pannuke-fusion prompt-stages b evaluate
python3 tools/lab.py run pannuke-fusion prompt-stages b replay
python3 tools/lab.py run pannuke-fusion prompt-stages d fit
python3 tools/lab.py run pannuke-fusion prompt-stages d evaluate
python3 tools/lab.py run pannuke-fusion prompt-stages d replay
python3 tools/lab.py run pannuke-fusion prompt-stage-figure
```

`fit` reuses a local checkpoint only if its hash matches the training record. `replay` reads committed per-tile AUROCs and count data and recomputes the published contrasts without a GPU or model checkpoints. Large checkpoint files stay under the ignored study runs directory. The two stages store separate per-run histories and per-tile readouts in [the evidence directory](evidence/prompt-conditioning).
