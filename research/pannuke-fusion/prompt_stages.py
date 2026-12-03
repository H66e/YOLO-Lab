"""Run the conditional stages of the PanNuke prompt-conditioning handoff."""
import argparse
import hashlib
import json
import math
import random
import time

import torch
from ultralytics.utils.loss import v8SegmentationLoss

from experiment import Cohort, SEEDS, fit as smoke_fit
from model import adapter, open_model, parameters
from prepare import EVIDENCE, ROOT, file_hash, write_json
from promptfusion import FilmOnlyFusion, PromptChannelBias, condition_bias

OUT = EVIDENCE / "prompt-conditioning"
RUNS = ROOT / "runs/prompt-conditioning"
PILOT = EVIDENCE / "split.json"
HANDOFF = ROOT / "claude_with_codex.md"
BASE_LR = .0001
EPOCHS = 40
BATCH = 8
ARMS = {
    "b": ("head", "head+bias", "hyperace+bias"),
    "c": ("head", "film", "hyperace+film", "hyperace+film+bias"),
    "d": ("head+bias", "head+bias+unfreeze"),
}


def configure():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def verify_route(stage):
    if stage == "a":
        return
    if stage == "b":
        smoke = json.loads((OUT / "stage-a/smoke.json").read_text())
        if smoke["initial_max_abs_error"] or len(smoke["history"]) != 2:
            raise ValueError("Stage A smoke evidence did not pass")
        return
    b = json.loads((OUT / "stage-b/results.json").read_text())
    if stage == "c":
        # The revised handoff §4 explicitly schedules C after the recorded B/D runs.
        d = json.loads((OUT / "stage-d/results.json").read_text())
        if d["next_stage"] != "stop":
            raise ValueError("Close the existing Stage D record before starting Stage C")
        return
    route = b["next_stage"]
    if stage == "d" and route == "c":
        route = json.loads((OUT / "stage-c/results.json").read_text())["next_stage"]
    if route != stage:
        raise ValueError(f"Previous stage authorizes {route}, not {stage}")


def build(arm, seed):
    torch.manual_seed(seed)
    model = open_model()
    head = model.model[-1]
    if arm == "film":
        channels = [layer[0].conv.in_channels for layer in head.savpe.cv1]
        fusion = FilmOnlyFusion(channels).cuda().eval()
    else:
        fusion = adapter(arm.split("+")[0], model, enable_film="film" in arm)
    # Use a dedicated seed so optional adapter allocation cannot change bias initialization.
    torch.manual_seed(seed + 1000)
    bias = PromptChannelBias().cuda().eval() if "bias" in arm else None
    return model, head, fusion, bias


def forward(head, fusion, bias, features, prompts, active=True, *, condition_film=True):
    active_prompts = prompts if active else None
    levels = fusion(features, active_prompts if condition_film else None)
    with condition_bias(head, bias, active_prompts):
        return head(levels.copy(), prompts)


def train(stage, arm, seed, cohort):
    path = RUNS / f"stage-{stage}" / f"{arm}-{seed}.pt"
    record_path = OUT / f"stage-{stage}/training/{arm}-{seed}.json"
    if path.is_file() and record_path.is_file():
        record = json.loads(record_path.read_text())
        assert record["checkpoint_sha256"] == file_hash(path)
        return
    model, head, fusion, bias = build(arm, seed)
    ids = cohort.ids[1]
    x, p = cohort.features_for(ids[:1]), cohort.prompts[:1][None]
    with torch.no_grad():
        raw, changed = head(x.copy(), p), forward(head, fusion, bias, x, p)
        assert torch.equal(raw[0], changed[0]) and torch.equal(raw[1][-1], changed[1][-1])
    neck = None
    if "unfreeze" in arm:
        from prompt_neck import NeckCohort, neck_layer
        neck_layer(model).requires_grad_(True)
        head.savpe.requires_grad_(True)
        neck = NeckCohort(cohort, json.loads(PILOT.read_text()))
        with torch.no_grad():
            torch.testing.assert_close(neck.prompts(model), cohort.prompts, atol=5e-5, rtol=1e-4)
    frozen_group = ({id(p) for part in (neck_layer(model), head.savpe) for p in part.parameters()}
                    if neck is not None else set())
    groups = [[p for p in head.parameters() if p.requires_grad and id(p) not in frozen_group]]
    added = list(fusion.parameters()) + (list(bias.parameters()) if bias is not None else [])
    if added:
        groups.append(added)
    if stage == "d":
        max_lr = [5e-6, 5e-5]
        if neck is not None:
            groups.append(list(neck_layer(model).parameters()) + list(head.savpe.parameters()))
            max_lr.append(5e-6)
    else:
        max_lr = [BASE_LR * .5] + ([BASE_LR * 5] if added else [])
    assert len({id(p) for group in groups for p in group}) == sum(map(len, groups))
    optimizer = torch.optim.AdamW(
        [{"params": params, "lr": rate} for params, rate in zip(groups, max_lr, strict=True)], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, steps_per_epoch=math.ceil(len(ids) / BATCH),
        epochs=EPOCHS, pct_start=5 / EPOCHS, anneal_strategy="cos")
    criterion = v8SegmentationLoss(model)
    head.training = True
    schedule, dropout = random.Random(seed), random.Random(seed + 2000)
    schedule_hash = hashlib.sha256()
    history = []
    started = time.monotonic()
    first_bias_gradient = None
    first_unfrozen_gradients = None
    best_value, best_epoch = -math.inf, None
    if stage == "d":
        from prompt_stage_score import validation
        validate = validation(model, neck is not None)
    path.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        state = dict(head=head.state_dict(), fusion=fusion.state_dict(),
                     bias=bias.state_dict() if bias is not None else None)
        if neck is not None:
            state["neck"] = neck_layer(model).state_dict()
        torch.save(state, path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)
    for epoch in range(1, EPOCHS + 1):
        order = list(ids)
        schedule.shuffle(order)
        total, steps, dropped = torch.zeros(4, device="cuda"), 0, 0
        for start in range(0, len(order), BATCH):
            keys = order[start:start+BATCH]
            batch, indices = cohort.train_batch(keys, schedule, return_indices=True)
            vectors = cohort.prompts if neck is None else neck.prompts(model)
            prompts = vectors[indices, None, :]
            if stage == "d":
                schedule_hash.update(json.dumps([keys, indices]).encode())
            else:
                schedule_hash.update(json.dumps(keys).encode())
                schedule_hash.update(prompts.detach().cpu().numpy().tobytes())
            active = dropout.random() > .2
            dropped += not active
            levels = cohort.features_for(keys) if neck is None else neck.features_for(keys, model)
            features = [x.repeat_interleave(2, dim=0) for x in levels]
            optimizer.zero_grad(set_to_none=True)
            loss, parts = criterion(forward(head, fusion, bias, features, prompts, active), batch)
            assert torch.isfinite(loss), (arm, seed, epoch)
            loss.backward()
            if bias is not None and active and first_bias_gradient is None:
                first_bias_gradient = bias.lam.grad.abs().item()
                assert first_bias_gradient > 0, "Prompt bias received no gate gradient"
            if neck is not None and first_unfrozen_gradients is None:
                first_unfrozen_gradients = [
                    sum(p.grad.detach().norm().item() for p in layer.parameters() if p.grad is not None)
                    for layer in (neck_layer(model), head.savpe)
                ]
                assert min(first_unfrozen_gradients) > 0, "Unfrozen neck/SAVPE did not receive gradients"
            optimizer.step()
            scheduler.step()
            total += parts
            steps += 1
        history.append(dict(epoch=epoch, loss=(total/steps).tolist(), steps=steps, dropped_steps=dropped,
                            learning_rates=scheduler.get_last_lr()))
        if epoch in (1, 5, 10, 20, 30, 40):
            print(stage, arm, seed, epoch, history[-1]["loss"], flush=True)
        if stage == "d":
            value = validate(arm, head, fusion, bias)
            history[-1]["validation_auc"] = value
            head.nc = 1
            head.training = True
            if value > best_value:
                best_value, best_epoch = value, epoch
                checkpoint()
            elif epoch - best_epoch >= 5:
                break
    assert scheduler.last_epoch == len(history) * math.ceil(len(ids) / BATCH)
    if stage != "d":
        checkpoint()
        best_epoch = EPOCHS
    write_json(record_path, dict(arm=arm, seed=seed, history=history, seconds=time.monotonic()-started,
        train_tiles=len(ids), initial_error=0, head_parameters=sum(p.numel() for p in groups[0]),
        fusion_parameters=parameters(fusion), bias_parameters=parameters(bias) if bias is not None else 0,
        first_bias_gate_gradient=first_bias_gradient, final_bias_gate=bias.lam.item() if bias is not None else None,
        best_epoch=best_epoch, first_unfrozen_gradients=first_unfrozen_gradients,
        schedule_sha256=schedule_hash.hexdigest(), split_sha256=file_hash(PILOT),
        checkpoint_sha256=file_hash(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("a", "b", "c", "d"))
    parser.add_argument("action", nargs="?", default="fit", choices=("fit", "evaluate", "replay"))
    args = parser.parse_args()
    configure()
    verify_route(args.stage)
    if args.action in ("evaluate", "replay"):
        from prompt_stage_score import evaluate
        evaluate(args.stage, replay=args.action == "replay")
        return
    pilot = json.loads(PILOT.read_text())
    cohort = Cohort(open_model(), pilot, [1])
    if args.stage == "a":
        smoke_fit("hyperace", 17, cohort, .001, OUT / "stage-a", RUNS, smoke=True, enable_film=True)
        return
    for arm in ARMS[args.stage]:
        for seed in SEEDS:
            train(args.stage, arm, seed, cohort)


if __name__ == "__main__":
    main()
