"""Search on one half, freeze decisions, then audit the other half of the existing cohort."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as coco

from candidate_engine import Engine, DEFAULT, retained_candidates
from prepare import EVIDENCE, file_hash, write_json
from score import matched_indices
from switch_study import OUT as SWITCH

OUT = EVIDENCE / "tuning"
CONF = (.001, .002, .005, .009, .01, .02, .03, .05, .06, .075, .1)
NMS = (.1, .2, .3, .4, .5, .6, .7, .8, .9)
GROUPS = [(s,b) for s in (17,31) for b in (1,2,3)]


def counts_for_grid(ids):
    engine = Engine()
    positions = {key:i for i,key in enumerate(engine.ground)}
    result = np.zeros((6,len(CONF),len(NMS),len(ids),2,3),dtype=np.int32)
    for g,(seed,bank) in enumerate(GROUPS):
        arrays = engine.arrays(f"hyperace-{seed}")
        columns = [engine.manifest["queries"].index([bank-1,3,c]) for c in (1,4)]
        for t,key in enumerate(ids):
            i = positions[key]
            labels, gt = engine.ground[key]
            start,end = arrays["gt_offsets"][i:i+2]
            inter = arrays["intersection"][start:end].astype(np.int32)
            iou = (inter/(coco.area(gt).astype(np.int32)[:,None]+arrays["area"][i]-inter)).T
            for c in range(2):
                for ci,conf in enumerate(CONF):
                    for ni,nms in enumerate(NMS):
                        _, chosen = retained_candidates(arrays["box"][i], arrays["probability"][i,:,columns[c]],conf,nms,150)
                        _, targets = matched_indices(iou[chosen],.5)
                        result[g,ci,ni,t,c] = [(labels[targets]==c).sum(),len(chosen),(labels==c).sum()]
        print('Completed selection grid',seed,bank,flush=True)
    return result


def metric(counts):
    tp,pred,gt = np.moveaxis(counts,-1,0)
    return np.stack([tp/gt,2*tp/(pred+gt)],axis=-1)


def chosen_counts(grid, policy):
    a,b = [CONF.index(c) for c in policy["confidence"]]
    n = NMS.index(policy["nms_iou"])
    return np.stack([grid[:,a,n,:,0],grid[:,b,n,:,1]],axis=2)


def select():
    split = json.loads((OUT/"split.json").read_text())
    with np.load(OUT/"selection-counts.npz") as z:
        assert z["ids"].tolist()==split["selection"]
        grid = z["counts"]
    baseline = {"confidence":[.05,.05],"nms_iou":.5}
    base = metric(chosen_counts(grid,baseline).sum(axis=1)).mean(axis=0)
    policies = {}
    for kind in ("shared","per_type"):
        candidates = []
        for a in CONF:
            for b in (CONF if kind=="per_type" else (a,)):
                for nms in NMS:
                    p = dict(confidence=[a,b],nms_iou=nms)
                    values = metric(chosen_counts(grid,p).sum(axis=1)).mean(axis=0)
                    diff = values-base
                    candidates.append((float(diff.min()),float(values[:,1].mean()),a,b,-nms,p,values))
        best = max(candidates,key=lambda x:x[:5])
        policies[kind] = dict(parameters=best[-2],selection_metrics=best[-1].tolist(),
                              selection_gains=(best[-1]-base).tolist(),all_four_positive=bool(best[0]>0))
    write_json(OUT/"selection.json",dict(split_sha256=file_hash(OUT/"split.json"),
                grid_sha256=file_hash(OUT/"selection-counts.npz"),baseline=baseline,policies=policies))


def audit():
    engine = Engine()
    selected = json.loads((OUT/"selection.json").read_text())
    split = json.loads((OUT/"split.json").read_text())
    assert selected["split_sha256"]==file_hash(OUT/"split.json")
    assert selected["grid_sha256"]==file_hash(OUT/"selection-counts.npz")
    policies = dict(baseline=selected["baseline"],user_strict={"confidence":[.01,.01],"nms_iou":.2})
    policies.update({k:v["parameters"] for k,v in selected["policies"].items()})
    arrays = {}
    run_ids = {}
    ids = list(engine.ground)
    for label,policy in policies.items():
        data = []
        run_ids[label] = []
        for seed,bank in GROUPS:
            p = DEFAULT | dict(seed=seed,bank=bank,confidence=policy["confidence"][0],
                               nms_iou=policy["nms_iou"])
            if policy["confidence"][1] != p["confidence"]:
                p["confidence_epithelial"] = policy["confidence"][1]
            result = engine.run(p)
            full = engine.get(result["id"])
            data.append([[[v["tp"],v["detections"],v["gt"]] for v in full["tiles"][k]["classes"]] for k in ids])
            run_ids[label].append(result["id"])
        arrays[label] = np.array(data,dtype=np.int32)
    with np.load(OUT/"selection-counts.npz") as z:
        selection_positions = [ids.index(k) for k in z["ids"]]
        for label,p in policies.items():
            np.testing.assert_array_equal(arrays[label][:,selection_positions],chosen_counts(z["counts"],p))
    np.savez_compressed(OUT/"audit-counts.npz",ids=ids,**arrays)
    write_json(OUT/"runs.json",dict(decision_sha256=file_hash(OUT/"selection.json"),run_ids=run_ids,policies=policies))
    report()


def report():
    split = json.loads((OUT/"split.json").read_text())
    runs = json.loads((OUT/"runs.json").read_text())
    assert runs["decision_sha256"]==file_hash(OUT/"selection.json")
    output = {}
    with np.load(OUT/"audit-counts.npz") as z:
        ids = z["ids"].tolist()
        for part in ("selection","audit","all"):
            positions = [ids.index(k) for k in split[part]] if part!="all" else list(range(len(ids)))
            base = z["baseline"][:,positions]
            metrics_base = metric(base.sum(axis=1))
            table = {}
            # Common resamples preserve the paired image structure over groups.
            draws = np.random.default_rng(20261205).integers(len(positions),size=(5000,len(positions)))
            weights = np.stack([np.bincount(row,minlength=len(positions)) for row in draws])
            base_boot = metric(np.einsum("dt,gtck->dgck",weights,base,optimize=True)).mean(axis=1)
            for label in runs["policies"]:
                array = z[label][:,positions]
                values = metric(array.sum(axis=1))
                group_delta = values-metrics_base
                boot = metric(np.einsum("dt,gtck->dgck",weights,array,optimize=True)).mean(axis=1)-base_boot
                ci = np.quantile(boot,[.00625,.99375],axis=0).transpose(1,2,0)
                table[label] = dict(metrics=values.mean(axis=0).tolist(),groups=values.tolist(),
                    gains=group_delta.mean(axis=0).tolist(),gains_ci=ci.tolist(),
                    groups_improving_all=int((group_delta>0).all(axis=(1,2)).sum()),
                    positive_all=bool((group_delta.mean(axis=0)>0).all()),
                    lower_bounds_positive=bool((ci[...,0]>0).all()))
            output[part] = dict(tiles=len(positions),estimates=table)
    write_json(OUT/"results.json",dict(groups=GROUPS,metric_order=["recall","f1"],type_order=["inflammatory","epithelial"],
        policies=runs["policies"],parts=output))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", nargs="?", choices=["scan","select","audit","report"])
    p.add_argument("--confidence", help="Appendix-I confidence range")
    p.add_argument("--nms", help="Appendix-I box NMS range")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.confidence is not None or args.nms is not None:
        if args.stage or (args.confidence, args.nms) != ("0.001:0.1", "0.05:0.3"):
            p.error("This diagnostic run requires --confidence 0.001:0.1 --nms 0.05:0.3")
        from diagnostic import DetectionDiagnostic
        DetectionDiagnostic(q4_nms=.20).tune(CONF)
        return
    if args.stage is None:
        p.error("Specify a stage or the confirmed appendix-I ranges")
    if args.stage=="scan":
        split=json.loads((OUT/"split.json").read_text())
        assert split["source_sha256"]==file_hash(SWITCH/"split.json")
        data=counts_for_grid(split["selection"])
        np.savez_compressed(OUT/"selection-counts.npz",ids=split["selection"],confidence=CONF,nms=NMS,counts=data)
    elif args.stage=="select":
        select()
    elif args.stage=="audit":
        audit()
    else:
        report()


if __name__=="__main__":
    main()
