"""The three tasks, the general benchmarks and their scoring (Section 4 and Appendix B).

    intent  Banking77 with the 77 intent names replaced by random codes C100-C999
    facts   EMERGE passages and question-answer triples from the 2025 updates; `facts_seen` asks questions from the
            training pool, `facts_withheld` asks the other half, whose passages were in training
    ner     CoNLL-2003 entities as JSON, with PER, ORG, LOC and MISC replaced by arbitrary keys

The code mappings, test samples and Dolly prompts are fixed by `DATA_SEED` and do not change with the training seed.
"""

import json
import random
import re

DATA_SEED = 0
N_TEST = 500
TRAIN_POOL = 3200  # 200 steps x 16 examples
FORWARD = ("intent", "facts", "ner")
TEST_OF = {"intent": "intent", "facts": "facts_seen", "ner": "ner"}


PARQUET = "refs/convert/parquet"


def _dataset(name, split, config=None, revision=None):
    from datasets import load_dataset

    if revision:
        return load_dataset(name, config, split=split, revision=revision)
    try:
        return load_dataset(name, config, split=split)
    except Exception:  # some datasets only load from the auto-converted parquet branch
        return load_dataset(name, config, split=split, revision=PARQUET)


# ---------------------------------------------------------------- tasks
def intent():
    tr, te = _dataset("PolyAI/banking77", "train"), _dataset("PolyAI/banking77", "test")
    names = tr.features["label"].names
    codes = dict(zip(sorted(names), random.Random(DATA_SEED).sample(range(100, 1000), len(names))))
    row = lambda r: {"prompt": f"Classify this banking customer message into its intent code.\n"  # noqa: E731
                               f"Message: {r['text']}\nCode:", "target": f"C{codes[names[r['label']]]}"}
    test = [row(r) for r in te]
    random.Random(DATA_SEED).shuffle(test)  # the test split is sorted by label
    train = [row(r) for r in tr]
    random.Random(DATA_SEED).shuffle(train)
    return train[:TRAIN_POOL], {"intent": test[:N_TEST]}


def facts():
    ds = _dataset("klimzaporojets/emerge-benchmark", "test", "default", revision=PARQUET)
    rows = [r for r in ds if r["delta_start"] >= "2025-01-01"]
    docs, qa = [], []
    for r in rows:
        docs.append({"prompt": f"Write the encyclopedia excerpt about {r['anchor_title']}.", "target": r["passage"]})
        for k in ("tkgu_add", "tkgu_mint_add"):
            for t in json.loads(r[k] or "[]"):
                s, p, o = t["triple_labels"]
                if any(re.fullmatch(r"Q\d+", x or "") for x in (s, p, o)):
                    continue  # skip triples whose labels are bare Wikidata identifiers
                qa.append({"prompt": f"Answer with a short name only.\nWhat is the '{p}' of {s}?", "target": o})
    seen, unique = set(), []
    for r in qa:  # first occurrence of each question, in order
        if r["prompt"] not in seen:
            seen.add(r["prompt"])
            unique.append(r)
    random.Random(DATA_SEED).shuffle(unique)
    half = len(unique) // 2
    train = docs + unique[:half]
    return train, {"facts_seen": unique[:half][:N_TEST], "facts_withheld": unique[half:][:N_TEST]}


def ner(train_pool=TRAIN_POOL):
    tr, te = _dataset("eriktks/conll2003", "train"), _dataset("eriktks/conll2003", "test")
    tags = tr.features["ner_tags"].feature.names
    codes = {k: f"K{c}" for k, c in zip(("PER", "ORG", "LOC", "MISC"),
                                         random.Random(DATA_SEED + 3).sample(range(10, 100), 4))}
    keys = ", ".join(sorted(codes.values()))

    def entities(r):
        out = {"PER": [], "ORG": [], "LOC": [], "MISC": []}
        cur, typ = [], None
        for w, t in zip(r["tokens"], r["ner_tags"]):
            lab = tags[t]
            if lab.startswith("B-") or (lab.startswith("I-") and typ != lab[2:]):
                if cur:
                    out[typ].append(" ".join(cur))
                cur, typ = [w], lab[2:]
            elif lab.startswith("I-"):
                cur.append(w)
            else:
                if cur:
                    out[typ].append(" ".join(cur))
                cur, typ = [], None
        if cur:
            out[typ].append(" ".join(cur))
        return out

    row = lambda r: {"prompt": f"Extract the named entities from the sentence as JSON with keys {keys} "  # noqa: E731
                               f"(lists of strings).\nSentence: {' '.join(r['tokens'])}\nJSON:",
                     "target": json.dumps({codes[k]: v for k, v in entities(r).items()})}
    keep = lambda r: len(r["tokens"]) > 3  # noqa: E731
    test = [row(r) for r in te if keep(r)]
    random.Random(DATA_SEED).shuffle(test)
    train = [row(r) for r in tr if keep(r)]
    random.Random(DATA_SEED).shuffle(train)
    return train[:train_pool], {"ner": test[:N_TEST]}


def load_task(name, steps=200):
    """Returns (training rows, {test name: rows}). The entity pool grows with the step budget, as in the paper."""
    if name == "intent":
        return intent()
    if name == "facts":
        return facts()
    if name == "ner":
        return ner(train_pool=16 * steps)
    raise ValueError(name)


def dolly_prompts(n=200):
    ds = _dataset("databricks/databricks-dolly-15k", "train")
    rows = [r["instruction"] for r in ds if not r["context"] and 20 < len(r["instruction"]) < 400]
    return random.Random(DATA_SEED).sample(rows, n)


# ---------------------------------------------------------------- task scoring
def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def lenient_match(preds, golds):
    """Share of answers that contain the normalised reference as a complete word sequence."""
    hits = sum(bool(_norm(g)) and f" {_norm(g)} " in f" {_norm(p)} " for p, g in zip(preds, golds))
    return hits / max(1, len(golds))


def entity_f1(preds, golds):
    """F1 over typed entity strings, pooled over sentences and keys. Invalid outputs count as empty."""
    tp = fp = fn = 0
    for p, g in zip(preds, golds):
        g = json.loads(g)
        try:
            d = json.loads(p.strip().split("\n")[0])
        except Exception:
            d = {}
        if not isinstance(d, dict):
            d = {}
        for k in g:
            ps = set(map(str, d.get(k, []) if isinstance(d.get(k, []), list) else []))
            gs = set(g[k])
            tp += len(ps & gs)
            fp += len(ps - gs)
            fn += len(gs - ps)
    return 2 * tp / max(1, 2 * tp + fp + fn)


def score_task(test_name, preds, golds):
    preds = [p.split("<|im_end|>")[0].strip() for p in preds]  # literal end marker learnt as text (see text.py)
    if test_name == "ner":
        preds = [p[:p.find("}") + 1] if "}" in p else p for p in preds]  # keep the first JSON object
        return entity_f1(preds, golds)
    return lenient_match(preds, golds)


# ---------------------------------------------------------------- general benchmarks
def _words(t):
    return re.findall(r"\b\w+\b", t)


def _rel(rel, x, n):
    return x < n if rel == "less than" else x >= n


def ifeval_check(iid, kw, r):
    """Local checker for the supported IFEval instructions; None means the instruction is not supported."""
    kw = {k: v for k, v in (kw or {}).items() if v is not None}
    s = r.strip()
    if iid == "change_case:english_lowercase":
        return s == s.lower()
    if iid == "change_case:english_capital":
        return s == s.upper()
    if iid == "punctuation:no_comma":
        return "," not in s
    if iid == "detectable_format:json_format":
        t = re.sub(r"^```(json)?|```$", "", s, flags=re.M).strip()
        try:
            json.loads(t)
            return True
        except Exception:
            return False
    if iid == "length_constraints:number_words":
        return _rel(kw["relation"], len(_words(s)), kw["num_words"])
    if iid == "length_constraints:number_sentences":
        return _rel(kw["relation"], len(re.findall(r"[.!?]+(\s|$)", s)), kw["num_sentences"])
    if iid == "length_constraints:number_paragraphs":
        return len([p for p in re.split(r"\s?\*\*\*\s?", s) if p.strip()]) == kw["num_paragraphs"]
    if iid == "detectable_format:number_bullet_lists":
        return len(re.findall(r"^\s*[\*\-]\s", s, flags=re.M)) == kw["num_bullets"]
    if iid == "detectable_format:title":
        return re.search(r"<<[^\n]+>>", s) is not None
    if iid == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^\n\*]+\*", s)) >= kw["num_highlights"]
    if iid == "keywords:existence":
        return all(k.lower() in s.lower() for k in kw["keywords"])
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + re.escape(k) + r"\b", s, flags=re.I) for k in kw["forbidden_words"])
    if iid == "keywords:frequency":
        return _rel(kw["relation"], len(re.findall(r"\b" + re.escape(kw["keyword"]) + r"\b", s, flags=re.I)),
                    kw["frequency"])
    if iid == "keywords:letter_frequency":
        return _rel(kw["let_relation"], s.lower().count(kw["letter"].lower()), kw["let_frequency"])
    if iid == "startend:end_checker":
        return s.lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "startend:quotation":
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", s)) >= kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        return kw["postscript_marker"].lower() in s.lower()
    return None


def ifeval_items():
    """IFEval prompts whose instructions are all supported by `ifeval_check`."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return [r for r in rows
            if all(ifeval_check(i, k, "x") is not None for i, k in zip(r["instruction_id_list"], r["kwargs"]))]


def ifeval_score(items, responses):
    """Share of prompts for which every instruction passes."""
    ok = [all(ifeval_check(i, k, resp) for i, k in zip(it["instruction_id_list"], it["kwargs"]))
          for it, resp in zip(items, responses)]
    return sum(ok) / max(1, len(ok))


def mmlu_items(n=1000):
    ds = _dataset("cais/mmlu", "test", "all")
    return [ds[i] for i in random.Random(DATA_SEED).sample(range(len(ds)), n)]


def gsm_items(n=250):
    ds = _dataset("openai/gsm8k", "test", "main")
    return [ds[i] for i in range(n)]


GSM_SUFFIX = "\nSolve step by step and end with 'The answer is N'."


def gsm_score(responses, items):
    """Share of responses whose last number equals the reference answer."""
    ok = 0
    for r, it in zip(responses, items):
        gold = it["answer"].split("####")[-1].strip().replace(",", "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", r.replace(",", ""))
        ok += bool(nums) and float(nums[-1]) == float(gold)
    return ok / max(1, len(items))
