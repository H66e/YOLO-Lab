# Can a new reference box switch the selected nucleus type?

On **274 previously unused PanNuke tiles containing both types**, the frozen YOLOE + HyperACE model failed the registered test for bidirectional selectivity. With three unseen references per type, switching to the epithelial reference helped recover epithelial nuclei. Switching to the inflammatory reference actually missed more inflammatory nuclei. This distinction was hidden by averaging the two classes into a single score.

| Annotated nucleus | Recall with its own reference | Recall with the opposite reference | Paired difference | Adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| Inflammatory, 1,484 instances | 32.41% | 40.51% | **−8.10 pp** | [−9.76, −6.33] |
| Epithelial, 4,873 instances | 18.16% | 12.62% | **+5.54 pp** | [+4.40, +6.63] |

Each difference compares predictions on the same annotated nuclei. A positive value favors the requested type. Estimates pool nuclei within type and give equal weight to three banks and two seeds. Only **29 of 274 tiles** improved for both classes after averaging over banks and seeds. Both seeds showed the inflammatory loss and epithelial gain. The intervals use 5,000 paired tile resamples and 97.5% marginal intervals for the two primary directions. They condition on the fitted checkpoints and the selected references. [Registered protocol](PROTOCOL.md) · [Per-seed and per-bank estimates](../evidence/switch/results.json)

## Designing a harder test

The first pilot contained eight mixed tiles and used reference boxes seen during adaptation. Both categories need to be present for a change of prompt to demonstrate type selection within an image. Fold 3 contained 282 mixed tiles. Excluding the eight previously evaluated left 274 across 14 tissues. Decoded-image hashes were unique across the new queries, new references and original pilot images. The split establishes separation at the tile level. [Tile list and hashes](../evidence/switch/split.json)

We fixed the queries, reference coordinates and decision rule before inference. Nine previously unused fold-1 support tiles supplied 18 boxes. On each support tile, we chose one interior box of each type, with no overlap between the two boxes. A three-shot bank therefore supplies **the same three source images** for either prompt. The reference box selects a different nucleus within each image. Each of the four checkpoints retained its pilot validation threshold of 0.05. [Exact reference pairs](../evidence/switch/split.json) · [Checkpoint and prediction hashes](../evidence/switch/inference.json)

## Following individual nuclei across the swap

Each prompt's predictions were matched one-to-one to the union of the two annotated types at mask IoU strictly above 0.5. Following the same ground-truth nucleus across both calls yields four mutually exclusive outcomes. Percentages below are among all annotated nuclei of the row's type, averaged over the three unseen banks and two HyperACE seeds.

| Annotated nucleus | Own prompt only | Opposite prompt only | Both prompts | Neither prompt |
| --- | ---: | ---: | ---: | ---: |
| Inflammatory | 7.61% | 15.71% | 24.80% | 51.88% |
| Epithelial | 10.10% | 4.56% | 8.06% | 77.28% |

The registered example is the lowest-index eligible query, `f3-0050`, with 4 inflammatory and 8 epithelial nuclei. Using the first unseen bank and seed 17, the inflammatory prompt returned nine masks, matching four inflammatory nuclei and one epithelial nucleus. The epithelial prompt returned six masks, matched the same four inflammatory nuclei and recovered none of the eight epithelial nuclei. Outlines come from the annotations and gray fills from the actual predicted masks. [Plotting code](../switch_figures.py)

![Both ground-truth nucleus types and the predictions from each reference on the registered example](../evidence/switch/mixed-case.png)

## Why the reference bank mattered

Each three-shot bank favored a different balance of recall. For bank 1, the inflammatory reference returned 10.90 masks per tile on average and the epithelial reference 5.32. For bank 3, the ordering reversed to 5.39 and 13.12. That raised a question the registered analysis could not resolve by itself. Did the reference change which nuclei ranked highest, or mostly how many masks cleared the threshold?

In a **post-hoc diagnostic**, each prompt kept its highest-scoring K masks, with K equal to the smaller output count within the tile/bank/seed pair. All 1,644 pairs stayed in the analysis, including the 431 with K = 0. At equal counts the average recall differences shrank to **+0.93 pp inflammatory** and **+1.26 pp epithelial**. The large original shifts were sensitive to the number of returned masks. A small advantage in the ranking of the retained masks survived. This check uses both outputs to choose K and describes only candidates above the original threshold. [Diagnostic decision](COUNT-CONTROL.md) · [Counts and paired effects](../evidence/switch/equal_counts.json)

![Recall differences by bank before and after imposing equal prediction counts](../evidence/switch/bank-effects.png)

## Controls and limits

| Model and reference condition | Inflammatory recall difference | Epithelial recall difference |
| --- | ---: | ---: |
| HyperACE, unseen, three shots (primary) | −8.10 pp | +5.54 pp |
| Native YOLOE head, unseen, three shots | −8.13 pp | +5.57 pp |
| HyperACE, familiar training banks, three shots | +4.31 pp | −3.83 pp |
| HyperACE, unseen, one shot | +2.06 pp | +0.87 pp |

The native head showed nearly the same reversal. Familiar banks reversed the direction again, but those banks used different source images across types, so this comparison mixes familiarity and reference construction. The positive one-shot averages also hide a seed reversal. Seed 17 lost inflammatory recall, while seed 31 lost epithelial recall. The data support a reference-dependent change of output, with limited ability to select both requested types reliably. This study covers mixed tiles from one fold, two nucleus types and three new reference banks. Separate patients, new fold rotations and other nucleus types remain open. [Full controls, PQ and tile summaries](../evidence/switch/results.json)

The [fixed-candidate follow-up](../candidates/README.md) decoded every anchor on these same tiles to measure which annotated nuclei already had a usable mask before thresholding, then scored each matched mask under both references.

## Reproduce the readout

Run from `research/pannuke-fusion/` using the [study environment](../README.md#reproduction). CPU replay uses the archived prediction and ground-truth RLE streams and requires no training or original tissue images. A second run on the study machine regenerated the same split, annotation archive, eight prediction streams, per-tile counts and summary file byte for byte.

```bash
.venv/bin/python switch_score.py
.venv/bin/python switch_audit.py
.venv/bin/python switch_figures.py
```

To repeat data selection and GPU inference, use the original pilot's assets and four lower-rate checkpoints under `runs/lower-lr/`. Then run the three CPU commands above. Rebuilding the pilot fits is described in the [parent study](../README.md#reproduction). The published inference manifest identifies the exact fitted files used for these results.

```bash
.venv/bin/python switch_study.py prepare
.venv/bin/python switch_study.py infer
```

The per-tile array keys identify reference set and model. Axes are seed (17, 31), bank, number of shots (1, 3), tile, annotated type (inflammatory, epithelial), and statistic. The NPZ stores tile IDs and field names. PanNuke-derived annotations and figures retain CC BY-NC-SA 4.0, with credit to Gamper et al. (2019, 2020) and RationAI's fold-preserving conversion. [Tile-level evidence](../evidence/switch/tile_counts.npz) · [Dataset attribution](../README.md#dataset-credit)
