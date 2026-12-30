"""Scores a checkpoint on the task tests and the general benchmarks. All scores are fractions in [0, 1]; the paper
reports them multiplied by 100."""

import torch

from . import tasks
from .text import autocast, chat, device_of, generate, padding_side


def general_items(n_mmlu=1000, n_gsm=250):
    return {"ifeval": tasks.ifeval_items(), "mmlu": tasks.mmlu_items(n_mmlu), "gsm8k": tasks.gsm_items(n_gsm)}


@torch.no_grad()
def mmlu_accuracy(tok, model, items, batch_size=16):
    """Four-way multiple choice by the largest next-token logit among the answer letters."""
    letters = ["A", "B", "C", "D"]
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in letters]
    device = device_of(model)
    model.eval()
    correct = 0
    with padding_side(tok, "left"), autocast(device):
        for b in range(0, len(items), batch_size):
            chunk = items[b:b + batch_size]
            prompts = [chat(tok, it["question"] + "\n" + "\n".join(f"{x}. {c}" for x, c in zip(letters, it["choices"]))
                            + "\nAnswer with the letter only.") for it in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
            pred = model(**enc).logits[:, -1, ids].argmax(-1).tolist()
            correct += sum(p == it["answer"] for p, it in zip(pred, chunk))
    return correct / max(1, len(items))


def evaluate(tok, model, tests, general=None):
    """tests: {test name: rows}; general: output of `general_items()` or None to skip the general benchmarks."""
    scores = {}
    for name, rows in tests.items():
        preds = generate(tok, model, [r["prompt"] for r in rows], max_new=128 if name == "ner" else 48)
        scores[name] = tasks.score_task(name, preds, [r["target"] for r in rows])
    if general:
        ife = general["ifeval"]
        scores["ifeval"] = tasks.ifeval_score(ife, generate(tok, model, [x["prompt"] for x in ife], max_new=512))
        scores["mmlu"] = mmlu_accuracy(tok, model, general["mmlu"])
        gsm = general["gsm8k"]
        responses = generate(tok, model, [g["question"] + tasks.GSM_SUFFIX for g in gsm], max_new=384)
        scores["gsm8k"] = tasks.gsm_score(responses, gsm)
    return scores


def summarise(scores, order):
    """Earlier-task, latest-task, three-task, general and overall means (Section 4). `order` lists the tasks."""
    task = {t: scores[tasks.TEST_OF[t]] for t in order}
    out = {"earlier": (task[order[0]] + task["facts"]) / 2, "latest": task[order[-1]],
           "tasks": sum(task.values()) / len(task)}
    if all(k in scores for k in ("ifeval", "mmlu", "gsm8k")):
        out["general"] = (scores["ifeval"] + scores["mmlu"] + scores["gsm8k"]) / 3
        out["overall"] = (3 * out["tasks"] + 3 * out["general"]) / 6
    return out
