"""Probe sets: questions and answers from the previous model, used to estimate which changes interfere with it."""

import torch

from .config import ProbeConfig
from .text import autocast, device_of, end_token_ids, generate, padding_side, user_turn_prefix


@torch.no_grad()
def generate_probes(tok, model, config=None, seed=0):
    """Self-elicited probes (Section 3.1). The model is given the beginning of a user turn and completes the question
    by sampling; duplicates and questions shorter than `min_words` are discarded, and the same model answers up to
    `max_pairs` distinct questions greedily. No stored examples of earlier tasks are used.

    Returns a list of {'prompt': question, 'target': answer} rows."""
    cfg = config or ProbeConfig.default()
    device = device_of(model)
    prefix = user_turn_prefix(tok)
    ends = end_token_ids(tok)
    torch.manual_seed(seed)
    model.eval()
    questions, seen = [], set()
    with padding_side(tok, "left"), autocast(device):
        for _ in range(cfg.max_candidates // cfg.batch):
            enc = tok([prefix] * cfg.batch, return_tensors="pt", add_special_tokens=False).to(device)
            out = model.generate(**enc, max_new_tokens=cfg.question_tokens, do_sample=True,
                                 temperature=cfg.temperature, top_p=cfg.top_p, pad_token_id=tok.pad_token_id)
            for row in out[:, enc["input_ids"].shape[1]:].tolist():
                cut = min([row.index(e) for e in ends if e in row] or [len(row)])
                q = tok.decode(row[:cut], skip_special_tokens=True).strip()
                if len(q.split()) >= cfg.min_words and q not in seen:
                    seen.add(q)
                    questions.append(q)
            if len(questions) >= cfg.max_pairs:
                break
    questions = questions[:cfg.max_pairs]
    answers = generate(tok, model, questions, max_new=cfg.answer_tokens)
    return [{"prompt": q, "target": a} for q, a in zip(questions, answers)]


def answer_prompts(tok, model, prompts, max_new=256):
    """The model's own greedy answers to fixed prompts, e.g. Dolly instructions for distillation or the Dolly probe
    control. Returns a list of {'prompt', 'target'} rows."""
    return [{"prompt": p, "target": a} for p, a in zip(prompts, generate(tok, model, prompts, max_new=max_new))]
