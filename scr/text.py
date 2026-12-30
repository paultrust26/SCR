"""Chat formatting, batching and greedy generation shared by training, probing and evaluation."""

import random
from contextlib import contextmanager

import torch

# Every training target ends with this literal string, as in the paper's runs. Tokenisers without it as a special
# token learn it as text; the scorer strips it again (Appendix B, "Answer format").
ANSWER_SUFFIX = "<|im_end|>"
MAX_LENGTH = 384


def device_of(model):
    return next(model.parameters()).device


def autocast(device):
    """bfloat16 autocast on GPU, a no-op on CPU."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def chat(tok, user):
    """A single user turn followed by the start of the assistant turn. Thinking is disabled where supported."""
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def user_turn_prefix(tok):
    """The chat template up to the point where the user's text would begin."""
    marker = "\x00USER\x00"
    text = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                   add_generation_prompt=False, enable_thinking=False)
    return text.split(marker)[0]


def end_token_ids(tok):
    return {tok.eos_token_id, tok.convert_tokens_to_ids(ANSWER_SUFFIX)} - {None, tok.unk_token_id}


def collate(tok, rows, max_length=MAX_LENGTH, suffix=ANSWER_SUFFIX):
    """Right-padded batch with the prompt masked out of the labels. Rows are dicts with 'prompt' and 'target'."""
    ids, labels = [], []
    for r in rows:
        prompt = tok(chat(tok, r["prompt"]), add_special_tokens=False).input_ids
        answer = tok(r["target"] + suffix, add_special_tokens=False).input_ids
        ids.append((prompt + answer)[:max_length])
        labels.append(([-100] * len(prompt) + answer)[:max_length])
    width = max(map(len, ids))
    pad = tok.pad_token_id
    return {"input_ids": torch.tensor([x + [pad] * (width - len(x)) for x in ids]),
            "labels": torch.tensor([y + [-100] * (width - len(y)) for y in labels]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids])}


def microbatches(tok, rows, size=4, seed=0, max_length=MAX_LENGTH):
    """Endless stream of collated micro-batches. The rows are reshuffled on every pass; a final partial batch is dropped,
    so a training stage may present the same example more than once."""
    if len(rows) < size:
        raise ValueError(f"need at least {size} rows, got {len(rows)}")
    rng = random.Random(seed)
    while True:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order) - size + 1, size):
            yield collate(tok, [rows[j] for j in order[i:i + size]], max_length)


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@contextmanager
def padding_side(tok, side):
    old = tok.padding_side
    tok.padding_side = side
    try:
        yield
    finally:
        tok.padding_side = old


@torch.no_grad()
def generate(tok, model, prompts, max_new=256, batch_size=32):
    """Greedy answers to single-turn prompts, in the original order."""
    model.eval()
    device = device_of(model)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out = [None] * len(prompts)
    with padding_side(tok, "left"), autocast(device):
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tok([chat(tok, prompts[i]) for i in idx], return_tensors="pt", padding=True).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                out[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out
