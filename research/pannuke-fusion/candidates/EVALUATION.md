# Parameter experiments without the web interface

The local web interface and HTTP server have been removed. The evaluator, raw candidate cache, checkpoints and experiment data remain available. The **50 saved runs** were archived before removal, including each run's parameters, creation timestamp, provenance, summary and all 274 per-tile results. The archive preserves the original JSON bytes and records their SHA-256 values.

[Run index and summaries](../evidence/parameter-history/manifest.json) · [Complete records](../evidence/parameter-history/experiments.tar.gz) · [Candidate-cache hashes](../evidence/parameter-history/cache-manifest.json)

## Run from the repository root

```bash
# Verify the archived records without requiring model weights or GPU execution.
python3 tools/lab.py run pannuke-fusion parameter-history
# Restore missing local records; different existing files are never overwritten.
python3 tools/lab.py run pannuke-fusion parameter-history --restore

# Reuse the frozen candidates with the selected per-type thresholds.
python3 tools/lab.py run pannuke-fusion evaluate-candidates \
  --model hyperace --seed 17 --bank 1 --shots 3 \
  --confidence 0.02 --confidence-epithelial 0.002 --nms-iou 0.20

# Load the user's earlier run parameters, or use --parameters with an exported JSON.
python3 tools/lab.py run pannuke-fusion evaluate-candidates --replay 056a57134e7125b5
```

The CLI also accepts `--mask-iou`, `--max-det`, `--ranking` and `--output /absolute/path/result.json`. `--output` exports the full per-tile record. Changing mask IoU changes the evaluation criterion; it does not improve the predicted masks. Changing the ranking readout changes only the fixed-candidate AUC calculation. The experiment identity still hashes the candidate source, cache and exact parameters, so identical inputs reuse the same stored record.

Local assets moved together to `runs/candidate-evaluation/`. The cache occupies about 355 MiB and is ignored by Git. It was preserved locally. On another checkout, prepare the [study assets](../README.md#reproduction) and [candidate evidence](README.md), then run `python3 tools/lab.py run pannuke-fusion cache-candidates` to regenerate it on CUDA. Subsequent parameter evaluation runs on CPU. The archive and aggregate scientific reports require no live website.

The [confidence/NMS study](../tuning/README.md) remains reproducible with the same evaluator. The later [score-calibration study](../calibration/README.md) has separate raw proposals, predictions and metrics on 128 new images. Original browser-era example results remain in [dashboard-experiments.json](../evidence/candidates/dashboard-experiments.json) as historical evidence. [candidate_verify.py](../candidate_verify.py) reruns the 13,152 original tile/prompt comparisons directly and writes a separate CLI verification record.
