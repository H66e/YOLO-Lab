# Which nuclei already have a usable mask before filtering?

On 274 mixed PanNuke tiles, roughly **89% of annotated nuclei of either type had a raw candidate mask above 0.50 IoU**. Most of that coverage disappeared at the existing confidence cutoff. On fixed representatives of the covered nuclei, the mean within-tile AUROC of the inflammatory-minus-epithelial probability difference was **0.553**. Three of the six seed/bank combinations ranked the two types in the wrong direction. [Registered protocol](PROTOCOL.md) · [Full results](../evidence/candidates/results.json)

![Raw mask coverage, confidence attrition and ranking under each bank for both HyperACE seeds](../evidence/candidates/coverage-and-ranking.png)

## Where masks disappear

Each checkpoint produced 3,024 masks per tile. We decoded all of them at the annotation resolution and computed their pixel intersections with each annotated nucleus. Coverage counts a nucleus if any retained candidate exceeds the IoU cutoff. The confidence and final-output rows use that nucleus type's own prompt. Percentages are averaged equally over the two HyperACE seeds and three unseen three-shot banks. Geometry is shared across banks within each fit.

| Candidate set | Inflammatory (1,484 nuclei) | Epithelial (4,873 nuclei) |
| --- | ---: | ---: |
| All raw candidates, IoU > 0.50 | **88.71%** | **88.65%** |
| All raw candidates, stricter IoU > 0.75 | 62.80% | 57.21% |
| Own-prompt score > 0.05, IoU > 0.50 | 32.52% | 18.26% |
| After NMS and detection cap, IoU > 0.50 | 32.41% | 18.16% |

For raw coverage at 0.50, the paired tile-bootstrap 95% intervals were [83.65%, 92.74%] and [87.19%, 90.03%]. The native YOLOE control gave 88.81% and 88.81%. At the pilot operating point the confidence filter accounted for almost all observed coverage loss. The stricter-IoU row shows remaining boundary error. The annotations identify an upper bound on coverage. Selecting every candidate would also admit false positives.

## Does the right type rank higher on the same mask?

Within each fit we selected one representative per covered nucleus by joint one-to-one mask matching, using geometry alone. The same anchor was scored by both prompts in each of three unseen banks. The primary margin was P(inflammatory prompt) minus P(epithelial prompt), where P is the head's sigmoid score. In a tile with both types represented, AUROC counts how often an inflammatory nucleus has a larger margin than an epithelial nucleus, giving ties half credit. The two seeds had 263 and 265 eligible tiles respectively. Each eligible tile had equal weight.

| Reference bank | Probability difference, seed 17 | Probability difference, seed 31 | Logit difference, seed 17 | Logit difference, seed 31 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.756 | 0.744 | 0.760 | 0.760 |
| 2 | 0.400 | 0.453 | 0.584 | 0.552 |
| 3 | 0.406 | 0.557 | 0.762 | 0.785 |
| **Mean over seeds and banks** | **0.553** | | **0.700** | |

The primary AUROC's 95% interval was [0.537, 0.569]. Its mean exceeded chance, but it failed the registered across-bank consistency criterion. The more literal check asks whether an individual nucleus's own prompt gets the higher score. This happened for **36.37% of matched inflammatory nuclei** and **74.45% of matched epithelial nuclei**, with ties split equally.

The prespecified logit check used the same anchors. Subtracting the scores **before** sigmoid gave AUROC 0.700 [0.683, 0.717], with all six estimates above 0.5. The paired increase over the probability margin was 0.148 [0.132, 0.164]. Sigmoid preserves the ordering of the two prompts on any one nucleus, but compresses their score gap by a different amount on different nuclei. That changes how nuclei rank against one another. The native YOLOE head showed a similar shift from 0.551 to 0.700. These results locate a type signal in the frozen scoring head. Its value for selecting masks at deployment requires a separate precision and recall evaluation.

Use the [command-line evaluator](EVALUATION.md) to change thresholds and run comparative experiments on this cohort. All 50 records from the former web interface have been archived with their complete per-tile results.

## Checks and replay

1. We froze the split, three reference banks, four checkpoint hashes, matching rule and ranking endpoints before measuring the cohort. Geometry was checked on every inference batch by reversing the prompt order. Boxes, coefficients and mask prototypes were identical, and score channels followed the permutation. [Inference manifest](../evidence/candidates/inference.json)
2. Across the four checkpoints the run decoded **3,314,304 masks**. The CPU analysis reconstructs IoU from integer areas and intersections for every anchor. The final stage is read from the previous study's archived masks. We checked that every final-stage hit also had an above-threshold raw hit.
3. To audit the difference between the two score margins, we verified the stored probabilities against sigmoid of the stored logits and reproduced both AUROCs via the Mann–Whitney rank sum in every eligible tile. A second full inference run also checked all 3,024 masks on the first tile of each fit against independent CPU COCO RLE IoUs. The rerun produced byte-identical overlap/score archives and per-nucleus assignments.
4. These intervals resample whole tiles, conditional on these checkpoints and three banks. Ranking is conditional on geometric matches to two labelled types. This is a diagnostic on the same fold used for the previous switch test. [Previous study and dataset attribution](../switch/README.md)

From `research/pannuke-fusion/`, the committed archives support CPU replay of all coverage, ranking and figure calculations using the study environment.

```bash
.venv/bin/python candidate_score.py
.venv/bin/python candidate_figure.py
```

To regenerate raw evidence on CUDA, reuse the pilot's low-rate checkpoints and the materialized switch tiles and references. [Environment and weights](../README.md#reproduction) · [Switch data preparation](../switch/README.md#reproduce-the-readout)

```bash
.venv/bin/python candidate_infer.py --smoke
.venv/bin/python candidate_infer.py
```

Each checkpoint NPZ contains tile IDs, the area of every anchor mask, the full integer nucleus-by-anchor intersection matrix and GT offsets. Candidate IDs are level-major flattened anchor indices and are local to a tile and a fit. The score table stores paired probabilities and logits for every anchor having an IoU > 0.50 with any of the annotated targets. Use `score_offsets` and `scored_anchors` to locate its rows (bank order 1–3, type order inflammatory/epithelial). Each companion `-matches.npz` stores the best and assigned IoU, assigned anchor ID (−1 for unmatched), per-tile coverage, ranking and prompt wins. Ground-truth order follows the archived two-type masks. [Numerical evidence](../evidence/candidates) · [CPU scorer](../candidate_score.py) · [Plotting code](../candidate_figure.py)
