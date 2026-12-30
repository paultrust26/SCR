"""Continual fine-tuning over a sequence of tasks, with an optional repair after each task (Algorithm 1).

At task k the model M_{k-1} first generates probes (or answers Dolly prompts for the Dolly control), the trainer
produces the fine-tuned model, and the repair edits only the change made during task k. The repaired model starts the
next task. Probes, the decomposition and the copy of the previous weights are discarded after each repair.
"""

import copy
import json
import random
import time
from pathlib import Path

import torch

from . import tasks
from .config import ProbeConfig, RepairConfig, load_config
from .edits import hard_threshold, remove_top_component
from .evaluate import evaluate, general_items, summarise
from .probes import answer_prompts, generate_probes
from .repair import scr_repair, snapshot
from .text import collate, microbatches
from .trainers import OnlineEWC, subspace_bases, train_stage

TRAINERS = ("sft", "freeze", "ewc", "base_kl", "lwf", "generated_replay", "subspace", "orthogonal")
REPAIRS = ("none", "scr", "dolly", "one_scale", "threshold", "top")
ORDERS = {"forward": tasks.FORWARD, "reverse": tasks.FORWARD[::-1]}


def default_steps(model_name):
    cfg = load_config()["training"]
    return cfg["steps_qwen3"] if "qwen3" in model_name.lower() else cfg["steps_other"]


def load_model(model_name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(device)
    return tok, model


def frozen_copy(model):
    teacher = copy.deepcopy(model).to(torch.bfloat16).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def run_sequence(model_name, order="forward", trainer="lwf", repair="scr", seed=0, steps=None, general=True,
                 evaluate_before_last_repair=True, out_path=None, device=None, repair_config=None, probe_config=None,
                 max_test=None, log=print):
    """Trains `model_name` on the tasks in `order` and returns the scores after every stage.

    trainer  one of TRAINERS; `lwf` is the trainer of the paper's main experiments
    repair   'scr'       SCR with self-elicited probes (the paper's method)
             'dolly'     SCR with the previous model's answers to Dolly prompts as probes
             'one_scale' one common scale fitted against the task loss
             'threshold' Gavish-Donoho hard threshold of each stage update
             'top'       removal of the largest singular component of each stage update
             'none'      no repair
    seed     training seed index; 0, 1 and 2 give training seeds 0, 1000 and 2000. Data and tests stay fixed.
    max_test score only the first `max_test` examples of each test set (for quick checks; the paper uses all)
    """
    if trainer not in TRAINERS or repair not in REPAIRS or order not in ORDERS:
        raise ValueError(f"trainer in {TRAINERS}, repair in {REPAIRS}, order in {tuple(ORDERS)}")
    t0 = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = load_config()
    tcfg, hp = cfg["training"], cfg["trainers"][trainer]
    rcfg, pcfg = repair_config or RepairConfig.default(), probe_config or ProbeConfig.default()
    steps = steps or default_steps(model_name)
    train_seed = 1000 * seed
    torch.manual_seed(train_seed)
    random.seed(train_seed)
    stages = ORDERS[order]
    result = {"model": model_name, "order": list(stages), "trainer": trainer, "repair": repair, "seed": seed,
              "steps": steps, "scores": {}, "summary": {}, "repairs": {}}

    def save():
        if out_path:
            Path(out_path).write_text(json.dumps(result, indent=1))

    tok, model = load_model(model_name, device)
    data = {s: tasks.load_task(s, steps) for s in tasks.FORWARD}
    tests = {k: v[:max_test] for s in tasks.FORWARD for k, v in data[s][1].items()}
    gen = general_items() if general else None
    dolly = tasks.dolly_prompts(tcfg["distill_prompts"])

    def score(tag):
        result["scores"][tag] = evaluate(tok, model, tests, gen)
        result["summary"][tag] = summarise(result["scores"][tag], stages)
        log({"evaluated": tag, **result["summary"][tag]})
        save()

    def batches(rows, size=tcfg["micro_batch"]):
        return microbatches(tok, rows, size=size, seed=train_seed, max_length=tcfg["max_length"])

    score("stage0_base")
    ewc = teacher = distill_rows = bases = None
    if trainer == "ewc":  # general Fisher of the original model on its own Dolly answers; anchor = original model
        ewc = OnlineEWC(hp["lam"])
        rows = answer_prompts(tok, model, dolly, max_new=384)
        ewc.consolidate(model, (collate(tok, [r], tcfg["max_length"]) for r in rows))
    if trainer == "base_kl":  # the original model and its answers stay the teacher for every stage
        teacher = frozen_copy(model)
        distill_rows = answer_prompts(tok, model, dolly)
    if trainer == "subspace":
        bases = subspace_bases(model, hp["fraction"])

    for k, stage in enumerate(stages, 1):
        train_rows = data[stage][0]
        previous = probes = None
        if repair != "none":  # everything the repair needs from M_{k-1} is taken before training
            previous = snapshot(model, rcfg.targets)
            if repair == "scr":
                probes = generate_probes(tok, model, pcfg, seed=train_seed)
                result.setdefault("probe_examples", {})[stage] = [r["prompt"][:200] for r in probes[:8]]
            elif repair == "dolly":
                probes = answer_prompts(tok, model, dolly, max_new=pcfg.answer_tokens)
        if trainer in ("lwf", "generated_replay"):
            teacher = frozen_copy(model)
            distill_rows = (generate_probes(tok, model, pcfg, seed=train_seed) if trainer == "generated_replay"
                            else answer_prompts(tok, model, dolly))
        if trainer == "orthogonal":
            bases = subspace_bases(model, hp["fraction"])

        train_stage(model, batches(train_rows), steps, hp["lr"], accumulation=tcfg["accumulation"],
                    warmup=tcfg["warmup"], clip=tcfg["clip"], teacher=teacher,
                    distill_batches=batches(distill_rows) if distill_rows else None, beta=hp.get("beta", 0.0),
                    ewc=ewc, bases=bases, freeze_layers=hp.get("layers", 0), log=log)
        if trainer in ("lwf", "generated_replay"):
            teacher = distill_rows = None

        tag = f"stage{k}_{stage}"
        if repair != "none":
            if evaluate_before_last_repair and k == len(stages):
                score(tag + "_pre_repair")
            if repair in ("scr", "dolly", "one_scale"):
                size = rcfg.batch_size
                result["repairs"][stage] = scr_repair(
                    model, previous, batches(probes, size) if probes else iter(()), batches(train_rows, size), rcfg,
                    init="one_scale" if repair == "one_scale" else "ranked", log=log)
            elif repair == "threshold":
                result["repairs"][stage] = hard_threshold(model, previous, rcfg.targets)
            else:
                result["repairs"][stage] = remove_top_component(model, previous, rcfg.targets)
            del previous, probes
        if device.type == "cuda":
            torch.cuda.empty_cache()
        score(tag)
        if trainer == "ewc" and k < len(stages):  # add this task's Fisher and move the anchor
            rows = random.Random(tasks.DATA_SEED).sample(train_rows, min(hp["task_fisher_examples"], len(train_rows)))
            ewc.consolidate(model, (collate(tok, [r], tcfg["max_length"]) for r in rows))
    result["minutes"] = (time.time() - t0) / 60
    save()
    return result
