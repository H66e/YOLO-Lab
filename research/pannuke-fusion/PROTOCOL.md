# PanNuke pilot protocol

A fixed target tile is queried twice, first with an inflammatory nucleus and then with an epithelial nucleus from other images. Can the model change which instances it returns? Does a YOLOv13 HyperACE residual at the input to the YOLOE segmentation head improve instance quality beyond a similarly sized convolutional residual?

## Split and prompts

Use the three original fold assignments as train, validation and test respectively. Select 192, 48 and 96 tiles by sorting the SHA-256 of the ASCII key `pannuke-pilot-v1/{fold}/{row}` within each fold. Retain empty-class queries. Check decoded RGB hashes for duplicates across the selected folds. The mirror supplies fold and tissue labels. Independence is assessed at tile level. Keep the original 256 × 256 masks for scoring.

Form three independent reference banks using only the selected training fold. Each bank has three distinct reference tiles per type, drawn without tile reuse across banks or types. Within a type, choose one eligible interior instance per tile (bounding box at least 6 × 6 pixels), using deterministic hash order. Reserve all 18 reference tiles from training queries. The one-box prompt uses the first reference of the corresponding three-box prompt. For three boxes, average unit SAVPE embeddings and normalize again. The trained model sees these banks. This tests cross-image transfer with familiar references, with full instance supervision on training queries.

## Controlled comparison

Freeze the pretrained YOLOE-v8s visual backbone, neck and SAVPE. Adapt the unfused box, class and instance-mask head with the native segmentation loss. Insert the pinned YOLOv13 HyperACE block between the three YOLOE feature levels and the head. Project each level to 32 channels, align on the middle grid, and return the context through three zero-initialized scalar residual gates. The convolutional control shares the input/output projections and gates, uses local convolutions on the aligned middle grid, and targets an adapter parameter count within 10% of HyperACE. The third arm has the native head alone. Check numerical identity at initialization.

Resize tiles to 384 square, freeze batch normalization running statistics and use FP32. Use AdamW (learning rate 0.001, weight decay 0.01), ten epochs, eight tiles per optimizer step including the final partial batch, and two seeds (17, 31). Each tile is queried for both types in the same step. Cycle or sample bank and shot count with a common seeded schedule across arms. No augmentation. Use the final epoch. Choose one shared confidence threshold per fitted arm/seed on fold 2 by maximum macro three-shot mask PQ across the banks, grid 0.05, 0.10, 0.20, 0.35, 0.50 (ties favor the higher threshold). Use box NMS at IoU 0.5 and a 150-instance cap per prompt.

## Decision and evidence

Primary outcome is macro mask PQ over the two types, averaged across the three three-shot banks. Pool TP, FP, FN and matched IoU within each type, pair masks one-to-one at strict IoU > 0.5. Compare HyperACE with both controls on identical tiles. Require positive improvements in both seeds and a positive lower endpoint of a 95% paired tile-bootstrap interval (2,000 resamples averaged across the two seeds) for both contrasts. Report F1, matched IoU, per-tile absolute count error, paired shot effects and a swapped-type prompt control. Retain predictions and per-tile scores so an alternative aggregation can be audited. Fold 3 is opened for model scoring after calibration choices are fixed. Record any deviation.

Run a small training-only smoke check before the full comparison. Stop on nonfinite loss, invalid masks or a failed split/identity check. Report an inconclusive or negative result under the same rules. This is a two-type, single-split study of H&E image analysis.

## Sources

- [PanNuke authors' dataset page](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) and [pinned Parquet conversion](https://huggingface.co/datasets/RationAI/PanNuke/tree/1f498f7bd6a85ef5f204c592b41ac881eab61005).
- [YOLOE visual prompt and segmentation implementation](https://github.com/THU-MIG/yoloe/tree/40cd606cabdbe2b566d6f14a6b162c89206e9a1b) and [YOLOv13 HyperACE implementation](https://github.com/iMoonLab/YOLOv13/tree/73289949533efac82bb5f72ec19b746618656bd2).
