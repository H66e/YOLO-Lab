"""Cache the frozen head outputs for interactive threshold and NMS experiments."""
import json

import numpy as np
import torch
from ultralytics.utils import ops

from candidate_infer import N_ANCHORS, OUT, THREE_SHOT, prompt_check
from experiment import Cohort, QUERIES
from model import adapter, open_model
from prepare import ROOT, file_hash, write_json
from switch_score import load_inputs
from switch_study import ARMS, OUT as SWITCH, SEEDS, verify_supports

CACHE = ROOT / "runs/candidate-dashboard/cache"


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ground, previous = load_inputs()
    provenance = json.loads((OUT/"inference.json").read_text())
    assert file_hash(SWITCH/"inference.json") == provenance["previous_inference_sha256"]
    split = json.loads((SWITCH/"split.json").read_text())
    verify_supports(split["banks"], split["supports"])
    cohort = Cohort(open_model(), dict(tiles=split["queries"], banks=split["banks"]), [3])
    ids = list(ground)
    CACHE.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            checkpoint = ROOT/"runs/lower-lr"/(name+".pt")
            assert file_hash(checkpoint) == previous["runs"][name]["checkpoint_sha256"]
            assert file_hash(OUT/(name+".npz")) == provenance["runs"][name]["evidence_sha256"]
            model = open_model()
            fusion = adapter(arm, model)
            state = torch.load(checkpoint, map_location="cuda", weights_only=True)
            model.model[-1].load_state_dict(state["head"])
            fusion.load_state_dict(state["fusion"])
            boxes, probabilities, logits = [], [], []
            for start in range(0, len(ids), 4):
                keys = ids[start:start+4]
                levels = fusion(cohort.features_for(keys))
                decoded, raw, _, _ = prompt_check(model.model[-1], levels, cohort.prompts[None].expand(len(keys), -1, -1))
                boxes.append(ops.xywh2xyxy(decoded[:, :4].transpose(1,2)).cpu().numpy())
                probabilities.append(decoded[:, 4:4+len(QUERIES)].transpose(1,2).contiguous().cpu().numpy())
                logits.append(raw.transpose(1,2).contiguous().cpu().numpy())
            arrays = dict(box=np.concatenate(boxes), probability=np.concatenate(probabilities), logit=np.concatenate(logits))
            with np.load(OUT/(name+".npz")) as prior:
                anchors, offsets = prior["scored_anchors"], prior["score_offsets"]
                for field in ("probability","logit"):
                    original = prior[field]
                    for t in range(len(ids)):
                        sl = slice(offsets[t],offsets[t+1])
                        np.testing.assert_array_equal(arrays[field][t,anchors[sl]][:,THREE_SHOT],
                                                      original[sl].reshape(-1,6))
            path = CACHE/(name+".npz")
            with path.with_suffix(".partial").open("wb") as out:
                np.savez(out, ids=ids, **arrays)
            path.with_suffix(".partial").replace(path)
            artifacts[name] = file_hash(path)
            print(f"Cached {name}: {N_ANCHORS} anchors on {len(ids)} tiles", flush=True)
    write_json(CACHE/"manifest.json", dict(schema=1, source=file_hash(OUT/"inference.json"), artifacts=artifacts,
                                            queries=QUERIES))


if __name__ == "__main__":
    main()
