"""CPU replay of geometric coverage, confidence attrition and paired ranking."""
import json

import numpy as np
from pycocotools import mask as coco
from scipy.special import expit
from scipy.stats import rankdata

from prepare import EVIDENCE, NAMES, TYPES, file_hash, write_json
from score import matched_indices, rle
from switch_score import load_inputs, rows
from switch_study import ARMS, OUT as SWITCH, SEEDS

OUT = EVIDENCE / "candidates"
STAGES = ("all_iou50", "all_iou75", "above_threshold", "final", "one_to_one")
RANK = ("probability_margin", "logit_margin", "inflammatory_score", "epithelial_score")


def auc(i, e):
    """Probability of an inflammatory instance beating an epithelial instance."""
    if not len(i) or not len(e):
        return np.nan
    left, right = i[:, None], e[None, :]
    return ((left > right).sum() + 0.5*(left == right).sum()) / (len(i)*len(e))


def final_hits(name, ground, record):
    path = SWITCH / "unseen" / (name+".jsonl.gz")
    assert file_hash(path) == record["streams"]["unseen"]
    output = {key: np.zeros((len(labels), 3), bool) for key, (labels, _) in ground.items()}
    seen = set()
    for key, b, shots, category, objects in rows(path):
        if shots != 3:
            continue
        assert (key,b,category) not in seen
        seen.add((key,b,category))
        labels, gt = ground[key]
        mask = labels == TYPES.index(category)
        selected = [target for target, keep in zip(gt, mask) if keep]
        if objects:
            iou = coco.iou([rle(item[1]) for item in objects], selected, [0]*len(selected))
            output[key][mask,b] = (iou > .5).any(axis=0)
    assert len(seen) == len(ground)*6
    return output


def score_run(name, archive, ground, record):
    ids = list(ground)
    assert archive["ids"].tolist() == ids
    area, inter = archive["area"], archive["intersection"]
    offsets, score_offsets = archive["gt_offsets"], archive["score_offsets"]
    anchor_ids = archive["scored_anchors"]
    probabilities, logits = archive["probability"], archive["logit"]
    np.testing.assert_allclose(expit(logits.astype(float)), probabilities, rtol=1e-6, atol=1e-7)
    final = final_hits(name, ground, record)
    coverage = np.zeros((len(ids), 2, 3, len(STAGES)), int)
    ranking = np.full((len(ids), 3, len(RANK)), np.nan)
    wins = np.zeros((len(ids), 2, 3))
    assigned, best_iou, assigned_iou = [], [], []
    for t, key in enumerate(ids):
        labels, gt = ground[key]
        gt_area = coco.area(gt).astype(np.int32)
        overlap = inter[offsets[t]:offsets[t+1]]
        iou = (overlap / (gt_area[:,None] + area[t] - overlap)).T
        valid = iou > .50
        maximum = iou.max(axis=0)
        sl = slice(score_offsets[t], score_offsets[t+1])
        anchors = anchor_ids[sl]
        assert np.array_equal(anchors, np.flatnonzero(valid.any(axis=1)))
        prob, logit = probabilities[sl].astype(float), logits[sl].astype(float)
        # Use the original full row axis so ties have the same index ordering as the pilot.
        idx, target = matched_indices(iou)
        selected = np.full(len(gt), -1, dtype=np.int32)
        selected[target] = idx
        hit = selected >= 0
        lookup = np.searchsorted(anchors, selected[hit])
        assert np.array_equal(anchors[lookup], selected[hit])
        chosen_prob, chosen_logit = prob[lookup], logit[lookup]
        is_inflammatory = labels[hit] == 0
        signed = chosen_prob[...,0] - chosen_prob[...,1]
        logit_diff = chosen_logit[...,0] - chosen_logit[...,1]
        for b in range(3):
            scores = (signed[:,b], logit_diff[:,b], chosen_prob[:,b,0], -chosen_prob[:,b,1])
            ranking[t,b] = [auc(x[is_inflammatory], x[~is_inflammatory]) for x in scores]
            # Independent Mann–Whitney rank-sum identity, with tied pooled ranks.
            n_i = int(is_inflammatory.sum())
            n_e = len(is_inflammatory) - n_i
            if n_i and n_e:
                for metric, x in enumerate(scores[:2]):
                    u = rankdata(x)[is_inflammatory].sum() - n_i*(n_i+1)/2
                    np.testing.assert_allclose(u/(n_i*n_e), ranking[t,b,metric], atol=1e-12)
        for c in range(2):
            at_type = labels == c
            covers = valid[anchors][:,at_type]
            margin = signed[labels[hit] == c] * (1 if c == 0 else -1)
            wins[t,c] = (margin > 0).sum(axis=0) + .5*(margin == 0).sum(axis=0)
            for b in range(3):
                above = covers[prob[:,b,c] > record["threshold"]].any(axis=0)
                post = final[key][at_type,b]
                if (post & ~above).any():
                    raise ValueError(f"Archived final masks violate pre-NMS coverage on {name}/{key}/{b}/{c}")
                coverage[t,c,b] = [(maximum[at_type] > .50).sum(), (maximum[at_type] > .75).sum(),
                                    above.sum(), post.sum(), hit[at_type].sum()]
        qualities = np.zeros(len(gt))
        qualities[target] = iou[idx,target]
        assigned.append(selected)
        best_iou.append(maximum)
        assigned_iou.append(qualities)
    return dict(coverage=coverage, ranking=ranking, wins=wins, assigned=np.concatenate(assigned),
                best_iou=np.concatenate(best_iou), assigned_iou=np.concatenate(assigned_iou))


def summarize(runs, counts, draws):
    # seed x tile x class x bank x stage
    coverage = np.stack([r["coverage"] for r in runs])
    rates = coverage.sum(axis=1) / counts.sum(axis=0)[None,:,None,None]
    wins = np.stack([r["wins"] for r in runs]).sum(axis=1)
    # seed x tile x bank x ranking metric; eligibility depends only on matching.
    ranks = np.stack([r["ranking"] for r in runs])
    eligible = np.isfinite(ranks[:,:,:,0])
    assert np.array_equal(eligible, np.broadcast_to(eligible[:,:,:1], eligible.shape))
    auc_cells = np.nanmean(ranks, axis=1)
    av_ranks = np.nan_to_num(ranks).mean(axis=2)
    weights = eligible[:,:,0].astype(int)
    rank_sums = np.einsum("dt,stm->dsm", draws, av_ranks, optimize=True)
    auc_boot = (rank_sums / (draws @ weights.T)[:,:,None]).mean(axis=1)
    coverage_boot = (draws @ coverage[:,:,:,0,0].mean(0)) / (draws @ counts)
    coverage_ci = np.quantile(coverage_boot, [.025,.975], axis=0).T
    auc_ci = np.quantile(auc_boot[:,0], [.025,.975])
    return dict(coverage=dict(zip(STAGES, rates.mean(axis=(0,2)).T.tolist())),
                coverage_iou50_by_seed=rates[:,:,0,0].tolist(), coverage_iou50_ci=coverage_ci.tolist(),
                eligible_tiles_by_seed=weights.sum(axis=1).tolist(),
                eligible_tile_fraction_by_seed=weights.mean(axis=1).tolist(),
                auc=dict(zip(RANK, auc_cells.mean(axis=(0,1)).tolist())),
                auc_ci=auc_ci.tolist(), auc_by_seed_bank=auc_cells[:,:,0].tolist(),
                logit_auc_by_seed_bank=auc_cells[:,:,1].tolist(),
                logit_auc_ci=np.quantile(auc_boot[:,1], [.025,.975]).tolist(),
                logit_minus_probability_ci=np.quantile(auc_boot[:,1]-auc_boot[:,0], [.025,.975]).tolist(),
                own_prompt_win_by_type=(wins / coverage.sum(axis=1)[:,:,:,4]).mean(axis=(0,2)).tolist(),
                own_prompt_win_by_seed_bank_type=(wins / coverage.sum(axis=1)[:,:,:,4]).transpose(0,2,1).tolist(),
                consistent_ranking=bool(auc_ci[0] > .5 and np.all(auc_cells[:,:,0] > .5)))


def main():
    ground, previous = load_inputs()
    provenance = json.loads((OUT/"inference.json").read_text())
    assert provenance["previous_inference_sha256"] == file_hash(SWITCH/"inference.json")
    labels = [targets for targets,_ in ground.values()]
    counts = np.stack([np.bincount(x,minlength=2) for x in labels])
    choices = np.random.default_rng(20261204).integers(len(ground), size=(5000,len(ground)))
    draws = np.stack([np.bincount(x,minlength=len(ground)) for x in choices])
    summary = {}
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            path = OUT / (name+".npz")
            assert file_hash(path) == provenance["runs"][name]["evidence_sha256"]
            with np.load(path) as archive:
                result = score_run(name, archive, ground, previous["runs"][name])
            np.savez_compressed(OUT/(name+"-matches.npz"), **result)
            runs.append(result)
        summary[arm] = summarize(runs, counts, draws)
    write_json(OUT/"results.json", dict(tile_count=len(ground), nuclei=dict(zip(NAMES,counts.sum(0).tolist())),
                                       seeds=SEEDS, banks=[0,1,2], estimates=summary))


if __name__ == "__main__":
    main()
