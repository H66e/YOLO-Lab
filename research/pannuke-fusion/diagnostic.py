"""Replay the four appendix-I diagnostics on 274 existing mixed PanNuke tiles."""
import argparse
import gzip
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pycocotools import mask as coco

from candidate_engine import DEFAULT, Engine, RUNS, retained_candidates
from candidate_score import OUT as CANDIDATES, auc
from prepare import EVIDENCE, file_hash, write_json
from score import matched_indices
from switch_study import OUT as SWITCH

NAME = "274_mixed_unseen_ref"
SEEDS = (17, 31)
BANKS = (1, 2, 3)
TYPES = ("inflammatory", "epithelial")
PANNUKE_CLASSES = (1, 4)
CONF = (.001, .005, .01, .02, .05)
NMS = (.05, .10, .15, .20)
IOU = .50
Q4_CONF = .02
TUNING_NMS = (*NMS, .30)
GRID_COLUMNS = ("kept_total", "high_iou_match", "type_correct", "unique_geometry_matches",
                "raw_covered_gt", "confidence_covered_gt", "nms_covered_gt", "gt",
                "confidence_high_iou_candidates")


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def mask_iou(data, i, gt):
    start, end = data["gt_offsets"][i:i+2]
    inter = data["intersection"][start:end].T.astype(np.int32)
    union = data["area"][i, :, None] + coco.area(gt).astype(np.int32) - inter
    return inter / union


class DetectionDiagnostic:
    def __init__(self, fold_name=NAME, *, q4_nms):
        if fold_name != NAME:
            raise ValueError(f"Only the appendix-I cohort {NAME} is registered")
        self.fold_name = fold_name
        self.engine = Engine()
        self.ground = self.engine.ground
        self.q4_nms = q4_nms
        self.output = EVIDENCE / f"diagnostic_{fold_name}"
        assert len(self.ground) == 274
        assert all(set(types) == {0, 1} for types, _ in self.ground.values())

    def q1_confidence_distribution(self, samples, wrong_scores):
        all_values = np.concatenate(samples)
        assert len(all_values) == 274 * 3024 * len(SEEDS) * len(BANKS)
        result = {f"pct_above_{threshold}": float(np.mean(all_values >= threshold))
                  for threshold in CONF}
        result.update(count=len(all_values), mean=float(all_values.astype(np.float64).mean()),
                      median=float(np.median(all_values)),
                      type_error_conf_mean=ratio(sum(float(v.sum(dtype=float)) for v in wrong_scores),
                                                 sum(len(v) for v in wrong_scores)))
        return result

    def q2_size_position_density_patterns(self):
        records = []
        for tile, (labels, gt) in self.ground.items():
            for i, (label, item, area) in enumerate(zip(labels, gt, coco.area(gt), strict=True)):
                y, x = np.nonzero(coco.decode(item))
                cx, cy = float(x.mean()), float(y.mean())
                height, width = item["size"]
                distance = min(cx, cy, width-1-cx, height-1-cy)
                records.append(dict(tile=tile, gt_index=i, type=TYPES[label], area_pixels=int(area),
                                    centroid_xy=[cx, cy], distance_to_edge_pixels=distance))
        areas = np.array([s["area_pixels"] for s in records])
        lower, upper = np.percentile(areas, [25, 75])
        bins = {"small": areas < lower, "medium": (areas >= lower) & (areas <= upper), "large": areas > upper}
        summary = dict(total=len(records), area_percentiles_pixels={"25": float(lower), "75": float(upper)},
                       by_size={key: dict(count=int(value.sum())) for key, value in bins.items()},
                       by_position=None, by_density=None,
                       pending=["position and density strata", "Q2 matched-FN operating point"])
        distance = np.asarray([r["distance_to_edge_pixels"] for r in records])
        summary["distance_to_edge_pixels"] = dict(minimum=float(distance.min()), median=float(np.median(distance)),
                                                 maximum=float(distance.max()))
        return summary, records

    def q3_confidence_nms_tuning_space(self, boxes, scores, ious, targets, category,
                                       confidence=CONF, nms_grid=NMS):
        high = ious > IOU
        valid = high.any(axis=1)
        raw_gt = high.any(axis=0)
        result = np.zeros((len(confidence), len(nms_grid), len(GRID_COLUMNS)), dtype=np.int64)
        for j, nms in enumerate(nms_grid):
            _, available = retained_candidates(boxes, scores, confidence[0], nms, DEFAULT["max_det"])
            for i, threshold in enumerate(confidence):
                passed = scores > threshold
                chosen = available[passed[available]]
                gated = high[passed].any(axis=0)
                detected = high[chosen].any(axis=0)
                _, gt = matched_indices(ious[chosen], IOU)
                result[i, j] = [len(chosen), int(valid[chosen].sum()), int((targets[gt] == category).sum()),
                                len(gt), int(raw_gt.sum()), int(gated.sum()), int(detected.sum()), len(targets),
                                int((passed & valid).sum())]
        return result

    def q4_type_accuracy_on_matched_candidates(self, boxes, probabilities, ious, labels, *, conf=Q4_CONF, nms=None):
        nms = self.q4_nms if nms is None else nms
        streams = [retained_candidates(boxes, probabilities[:, c], conf, nms,
                                       DEFAULT["max_det"])[1] for c in range(2)]
        anchors = np.concatenate(streams)
        predicted = np.repeat(np.arange(2), [len(x) for x in streams])
        confidence = probabilities[anchors, predicted]
        # Retain stream identity. A confidence-ordered tie leaves each GT matched once.
        order = np.argsort(-confidence, kind="stable")
        pred, target = matched_indices(ious[anchors[order]], IOU)
        matched = order[pred]
        true_types = labels[target]
        confusion = np.bincount(true_types*2 + predicted[matched], minlength=4).reshape(2, 2)
        p = probabilities[anchors[matched]].astype(float)
        margin = p[:, 0] - p[:, 1]
        value = auc(margin[true_types == 0], margin[true_types == 1])
        return confusion, float(value) if np.isfinite(value) else None, len(anchors), len(target)

    def collect(self, confidence=CONF, nms_grid=NMS, *, grid_only=False):
        samples = [[], []]
        wrong = [[], []]
        grid = np.zeros((2, 3, len(self.ground), 2, len(confidence), len(nms_grid), len(GRID_COLUMNS)),
                        dtype=np.int64)
        q4 = []
        for s, seed in enumerate(SEEDS):
            arrays = self.engine.arrays(f"hyperace-{seed}")
            probabilities = arrays["probability"]
            assert probabilities.shape[:2] == (274, 3024)
            for i, (tile, (labels, gt)) in enumerate(self.ground.items()):
                ious = mask_iou(arrays, i, gt)
                best = ious.argmax(axis=1)
                geometry_match = ious.max(axis=1) > IOU
                for b, bank in enumerate(BANKS):
                    columns = [self.engine.manifest["queries"].index([bank-1, 3, c]) for c in PANNUKE_CLASSES]
                    scores = probabilities[i][:, columns]
                    boxes = arrays["box"][i]
                    for c in range(2):
                        if not grid_only:
                            samples[c].append(scores[:, c])
                            wrong[c].append(scores[geometry_match & (labels[best] != c), c])
                        grid[s, b, i, c] = self.q3_confidence_nms_tuning_space(
                            boxes, scores[:, c], ious, labels, c, confidence, nms_grid)
                    if not grid_only:
                        matrix, ranking, n, m = self.q4_type_accuracy_on_matched_candidates(boxes, scores, ious, labels)
                        q4.append(dict(tile=tile, seed=seed, bank=bank, confusion=matrix.tolist(),
                                       within_tile_auroc=ranking, retained=n, matched=m))
            print(f"Finished seed {seed} on {len(self.ground)} tiles × {len(BANKS)} banks", flush=True)
        return samples, wrong, grid, q4

    @staticmethod
    def _plot_diagnostics(out, q1, q2, records):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for c, name in enumerate(TYPES):
            ax.plot(CONF, [100*q1[str(c)][f"pct_above_{threshold}"] for threshold in CONF], "o-", label=name.title())
        ax.set(xscale="log", xlabel="Confidence threshold", ylabel="Raw scores at or above threshold (%)")
        ax.legend()
        fig.savefig(out / "q1_confidence_distribution.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for name in TYPES:
            selected = [r for r in records if r["type"] == name]
            axes[0].hist([r["area_pixels"] for r in selected], bins=35, histtype="step", label=name.title())
            axes[1].hist([r["distance_to_edge_pixels"] for r in selected], bins=20, histtype="step", label=name.title())
        for x in q2["area_percentiles_pixels"].values():
            axes[0].axvline(x, color="black", linestyle=":", alpha=.7)
        axes[0].set(xlabel="GT mask area (pixels²)", ylabel="GT nuclei")
        axes[1].set(xlabel="Centroid distance to tile edge (pixels)", ylabel="GT nuclei")
        fig.suptitle("Q2 · GT geometry before failure stratification")
        axes[1].legend()
        fig.savefig(out / "q2_failure_patterns.png", dpi=150)
        plt.close(fig)

    def report(self):
        self.output.mkdir(exist_ok=True)
        samples, wrong, grid, q4_rows = self.collect()
        q1 = {str(c): self.q1_confidence_distribution(samples[c], wrong[c]) for c in range(2)}
        q2, features = self.q2_size_position_density_patterns()
        columns = GRID_COLUMNS
        totals = grid.sum(axis=(0, 1, 2, 3))
        q4_grid = grid.sum(axis=(0, 1, 2))[:, CONF.index(Q4_CONF), NMS.index(self.q4_nms)]
        for c, counts in enumerate(q4_grid):
            pre, post = counts[columns.index("confidence_high_iou_candidates")], counts[columns.index("high_iou_match")]
            q1[str(c)].update(confidence_pass_high_iou_candidates=int(pre), nms_kept_high_iou_candidates=int(post),
                              nms_loss_pct=ratio(pre-post, pre), nms_loss_confidence=Q4_CONF, nms_loss_iou=self.q4_nms)
        q3 = {str(conf): {str(nms): {key: int(value) for key, value in zip(columns, totals[i, j], strict=True)}
                          for j, nms in enumerate(NMS)} for i, conf in enumerate(CONF)}
        matrix = np.sum([row["confusion"] for row in q4_rows], axis=0)
        eligible = [row["within_tile_auroc"] for row in q4_rows if row["within_tile_auroc"] is not None]
        average_auc = float(np.mean(eligible))
        q4 = {str(c): dict(accuracy=ratio(matrix[c, c], matrix[c].sum()), auroc=average_auc,
                           tp=int(matrix[c, c]), fp=int(matrix[1-c, c]), fn=int(matrix[c, 1-c]))
              for c in range(2)}
        q4["summary"] = dict(confusion_true_rows_predicted_columns=matrix.tolist(),
                            overall_accuracy=ratio(np.trace(matrix), matrix.sum()),
                            mean_type_accuracy=float(np.mean([q4[str(c)]["accuracy"] for c in range(2)])),
                            eligible_tile_seed_bank_records=len(eligible),
                            mean_within_tile_probability_margin_auroc=average_auc,
                            retained=sum(s["retained"] for s in q4_rows),
                            matched=sum(s["matched"] for s in q4_rows))
        symptoms = []
        if all(v["pct_above_0.02"] < .4 and v["mean"] < .015 for v in q1.values()):
            symptoms.append("Case B")
        if q4["1"]["accuracy"] < .75 or average_auc < .65:
            symptoms.append("Case C")
        from io import TextIOWrapper
        for filename, rows in (("gt_geometry.jsonl.gz", features), ("q4_tile_counts.jsonl.gz", q4_rows)):
            with (self.output / filename).open("wb") as file:
                with gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed:
                    with TextIOWrapper(compressed, encoding="utf-8") as stream:
                        for row in rows:
                            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        np.savez_compressed(self.output / "q3_tile_grid.npz", counts=grid, columns=columns, seeds=SEEDS,
                            banks=BANKS, ids=list(self.ground), types=TYPES, confidence=CONF, nms=NMS)
        data = dict(fold=self.fold_name, timestamp=datetime.now(timezone.utc).isoformat(),
                    status="q2_grouping_pending", model="hyperace", seeds=SEEDS, banks=BANKS, shots=3,
                    source=dict(dense_cache_manifest_sha256=file_hash(RUNS/"cache/manifest.json"),
                        inference_manifest_sha256=file_hash(CANDIDATES/"inference.json"),
                        switch_split_sha256=file_hash(SWITCH/"split.json")),
                    settings=dict(iou_strict=IOU, q1_threshold_inclusive=True, q3_confidence=CONF, q3_nms=NMS,
                                  max_per_prompt=DEFAULT["max_det"], q4_confidence_strict=Q4_CONF, q4_nms=self.q4_nms),
                    q1_confidence_distribution=q1, q2_size_position_density=q2,
                    q3_tuning_space=q3, q4_type_accuracy=q4, recommendation=dict(
                        appendix_I_1_threshold=.30,
                        best_retained_high_iou_fraction=max(c["high_iou_match"]/max(1, c["kept_total"])
                                                           for row in q3.values() for c in row.values()),
                        appendix_I_3_simultaneous_conditions=symptoms,
                        user_confirmed_rule="Appendix I.1 priority"))
        self._plot_diagnostics(self.output, q1, q2, features)
        write_json(self.output / "diagnostic_report.json", data)
        print(self.output / "diagnostic_report.json", flush=True)
        return data

    def tune(self, confidence):
        record_path = self.output / "diagnostic_report.json"
        report = json.loads(record_path.read_text())
        recommendation = report["recommendation"]
        assert recommendation["best_retained_high_iou_fraction"] > recommendation["appendix_I_1_threshold"]
        _, _, grid, _ = self.collect(confidence, TUNING_NMS, grid_only=True)
        totals = grid.sum(axis=(0, 1, 2, 3))
        quality = totals[:, :, 1] / np.maximum(1, totals[:, :, 0])
        maxima = np.argwhere(quality == quality.max())
        if len(maxima) != 1:
            raise ValueError("The confirmed selection criterion produced a tie; specify a tie rule")
        ci, ni = maxima[0]
        policies = {"baseline": (Q4_CONF, self.q4_nms), "selected": (confidence[ci], TUNING_NMS[ni])}
        rows = []
        for seed in SEEDS:
            arrays = self.engine.arrays(f"hyperace-{seed}")
            for i, (tile, (labels, gt)) in enumerate(self.ground.items()):
                ious = mask_iou(arrays, i, gt)
                for bank in BANKS:
                    columns = [self.engine.manifest["queries"].index([bank-1, 3, c]) for c in PANNUKE_CLASSES]
                    scores = arrays["probability"][i][:, columns]
                    record = dict(seed=seed, tile=tile, bank=bank)
                    for mode, (conf, nms) in policies.items():
                        matrix, ranking, n, m = self.q4_type_accuracy_on_matched_candidates(
                            arrays["box"][i], scores, ious, labels, conf=conf, nms=nms)
                        record[mode] = dict(auc=ranking, retained=n, matched=m, confusion=matrix.tolist())
                    rows.append(record)
        summary = {}
        for mode in policies:
            values = [x[mode] for x in rows]
            aucs = [x["auc"] for x in values if x["auc"] is not None]
            summary[mode] = dict(auc=float(np.mean(aucs)) if aucs else None, eligible=len(aucs),
                                 retained=sum(x["retained"] for x in values), matched=sum(x["matched"] for x in values))
        paired = [x for x in rows if all(x[mode]["auc"] is not None for mode in policies)]
        baseline_auc = float(np.mean([x["baseline"]["auc"] for x in paired])) if paired else None
        selected_auc = float(np.mean([x["selected"]["auc"] for x in paired])) if paired else None
        pair = dict(eligible=len(paired), baseline_auc=baseline_auc, selected_auc=selected_auc,
                    delta=selected_auc-baseline_auc if paired else None)
        table = []
        for i, conf in enumerate(confidence):
            for j, nms in enumerate(TUNING_NMS):
                row = {key: int(value) for key, value in zip(GRID_COLUMNS, totals[i, j], strict=True)}
                table.append(dict(confidence=conf, nms=nms, counts=row, high_iou_fraction=float(quality[i, j])))
        out = self.output / "parameter_tuning"
        out.mkdir(exist_ok=True)
        np.savez_compressed(out / "tile_grid.npz", counts=grid, columns=GRID_COLUMNS, seeds=SEEDS,
                            banks=BANKS, ids=list(self.ground), confidence=confidence, nms=TUNING_NMS)
        with (
            (out / "paired_tile_scores.jsonl.gz").open("wb") as file,
            gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream,
        ):
            for row in rows:
                stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
        result = dict(source_diagnostic_sha256=file_hash(record_path), fold=self.fold_name, candidates=len(table),
                      objective="maximize retained high-IoU candidate fraction",
                      selected=table[ci*len(TUNING_NMS)+ni], policies=policies, summary=summary,
                      paired_within_tile_auroc=pair, search=table, selection_and_evaluation_use_same_tiles=True)
        write_json(out / "results.json", result)
        print(json.dumps({k: result[k] for k in ("selected", "summary", "paired_within_tile_auroc")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=(NAME,))
    parser.add_argument("--q4-nms", type=float, choices=(.20,), default=.20)
    config = parser.parse_args()
    torch.set_num_threads(1)
    DetectionDiagnostic(config.fold, q4_nms=config.q4_nms).report()


if __name__ == "__main__":
    main()
