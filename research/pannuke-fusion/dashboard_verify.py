"""Check the dashboard against the archived operating point and run controlled examples."""
import argparse
import json
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from candidate_score import OUT
from dashboard_engine import DEFAULT, Engine
from prepare import write_json
from switch_score import rows
from switch_study import ARMS, OUT as SWITCH, SEEDS


def compare(engine):
    archive = np.load(SWITCH/"tile_counts.npz")
    ids = list(engine.ground)
    assert archive["ids"].tolist() == ids
    checks = 0
    for arm in ARMS:
        stats = archive[f"unseen_{arm}"]
        for s,seed in enumerate(SEEDS):
            totals = {}
            for key,b,shots,c,objs in rows(SWITCH/"unseen"/f"{arm}-{seed}.jsonl.gz"):
                totals[key,b,shots,c] = len(objs)
            for b in range(3):
                for j,shots in enumerate((1,3)):
                    result = engine.run(DEFAULT | dict(model=arm,seed=seed,bank=b+1,shots=shots))
                    tile_data = engine.get(result["id"])["tiles"]
                    for t,key in enumerate(ids):
                        for c,category in enumerate((1,4)):
                            measured = tile_data[key]["classes"][c]
                            assert measured["detections"] == totals[key,b,shots,category]
                            old = stats[s,b,j,t,c]
                            assert measured["tp"] == old[0]+old[2]
                            checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        engine = Engine()
        engine.history = Path(folder)
        checks = compare(engine)
    examples = []
    for change in ({}, {"confidence":.02}, {"bank":2}, {"bank":2,"ranking":"logit"}):
        req = Request(f"http://127.0.0.1:{args.port}/api/run", json.dumps(DEFAULT|change).encode(),
                      {"Content-Type":"application/json"})
        with urlopen(req,timeout=120) as response:
            result = json.load(response)
        examples.append({k:result[k] for k in ("id","parameters","summary")})
    write_json(OUT/"dashboard-experiments.json",dict(original_tile_prompt_counts_checked=checks, experiments=examples))
    print(f"Verified {checks} tile/prompt detection and true-positive counts")


if __name__ == "__main__":
    main()
