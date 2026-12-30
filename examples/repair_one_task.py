"""Fine-tunes a model on one new task and repairs the update with SCR, on a Hugging Face model.

    python examples/repair_one_task.py --model Qwen/Qwen3-0.6B --task intent --steps 50

The previous model answers its own questions, the model is fine-tuned on the task, and SCR removes the parts of the
update that interfere with those answers while costing the task little. The script prints the probe and task losses,
the task score before and after repair, and the size of the edit. A GPU is recommended; the defaults are small so that
the example finishes in a few minutes.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scr import ProbeConfig, RepairConfig, generate_probes, scr_repair, snapshot  # noqa: E402
from scr.evaluate import evaluate  # noqa: E402
from scr.sequence import load_model  # noqa: E402
from scr.tasks import load_task  # noqa: E402
from scr.text import autocast, microbatches, to_device  # noqa: E402
from scr.trainers import train_stage  # noqa: E402


@torch.no_grad()
def mean_loss(model, batches, n=8):
    device = next(model.parameters()).device
    total = 0.0
    for _ in range(n):
        with autocast(device):
            total += float(model(**to_device(next(batches), device)).loss)
    return total / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--task", choices=["intent", "facts", "ner"], default="intent")
    ap.add_argument("--steps", type=int, default=50, help="fine-tuning steps (effective batch 16)")
    ap.add_argument("--probes", type=int, default=100, help="probe pairs (200 in the paper)")
    ap.add_argument("--repair-steps", type=int, default=100, help="Adam steps on the scales (300 in the paper)")
    ap.add_argument("--test", type=int, default=200, help="test examples to score")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_model(a.model, device)
    train, tests = load_task(a.task)
    name = next(iter(tests))
    tests = {name: tests[name][:a.test]}

    probes = generate_probes(tok, model, ProbeConfig.default(max_pairs=a.probes))  # from the model before training
    previous = snapshot(model)
    print(f"{len(probes)} probes, e.g. {probes[0]['prompt'][:80]!r}")
    print("probe loss before fine-tuning", round(mean_loss(model, microbatches(tok, probes)), 3))

    train_stage(model, microbatches(tok, train), a.steps, lr=2e-5, log=print)
    before = evaluate(tok, model, tests)[name]
    print("probe loss after fine-tuning", round(mean_loss(model, microbatches(tok, probes)), 3))

    stats = scr_repair(model, previous, microbatches(tok, probes), microbatches(tok, train),
                       RepairConfig.default(steps=a.repair_steps), log=print)
    after = evaluate(tok, model, tests)[name]
    print("probe loss after repair", round(mean_loss(model, microbatches(tok, probes)), 3))
    print(f"{name}: {100 * before:.1f} before repair, {100 * after:.1f} after")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()})


if __name__ == "__main__":
    main()
