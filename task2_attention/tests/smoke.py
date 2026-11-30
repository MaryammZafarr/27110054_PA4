"""Synthetic data in the atml-pa4-datasets schemas plus a tiny random Qwen2 model and a character tokenizer,
so every Task 2 stage can run end-to-end on a CPU without downloads. Numbers produced here are meaningless.

The synthetic MQAR generator below follows the published schema and invariants (keys 64-127, values 128-191,
filler 2-63, pairs at the start, near < 64, far in [128, 250]) but is NOT the course generator; the real run
always loads `scripts/mqar_generator.py` from the course data repository.
"""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import torch

from .. import config as C

SMOKE_GENERATOR = '''
import hashlib, random
T = 256
def make_example(split, k, regime, index):
    rng = random.Random(int.from_bytes(hashlib.sha256(f"smoke|{split}|{k}|{regime}|{index}".encode()).digest()[:8], "big"))
    keys, vals = rng.sample(range(64, 128), k), rng.sample(range(128, 192), k)
    tokens = [rng.randrange(2, 64) for _ in range(T)]
    for j in range(k):
        tokens[2 * j], tokens[2 * j + 1] = keys[j], vals[j]
    used, q = set(range(2 * k)), {}
    for j in rng.sample(range(k), k):
        src = 2 * j
        lo, hi = {"near": (1, 63), "far": (128, 250), "mixed": (1, 250)}[regime]
        cand = [p for p in range(2 * k + 1, T) if lo <= p - src <= hi and p not in used]
        p = rng.choice(cand)
        used.add(p); q[j] = p; tokens[p] = keys[j]
    qs = sorted((p, vals[j], 2 * j, p - 2 * j) for j, p in q.items())
    ex = {"id": f"{split}-{regime}-K{k}-{index:05d}", "split": split, "regime": regime, "K": k, "tokens": tokens,
          "query_positions": [x[0] for x in qs], "answer_ids": [x[1] for x in qs],
          "source_positions": [x[2] for x in qs], "distances": [x[3] for x in qs]}
    validate(ex)
    return ex
def validate(ex):
    x, q, d, s, a = ex["tokens"], ex["query_positions"], ex["distances"], ex["source_positions"], ex["answer_ids"]
    assert len(x) == T and len(q) == len(set(q)) == ex["K"]
    assert all(x[si] == x[p] and x[si + 1] == y and p - si == dd for p, si, y, dd in zip(q, s, a, d))
    if ex["regime"] == "near": assert all(1 <= v < 64 for v in d)
    if ex["regime"] == "far": assert all(128 <= v <= 250 for v in d)
'''

VOCAB = 512


def _save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _kv_case(rng, n_tok, position, distractors, idx):
    cid = f"CASE-{n_tok}-{position.upper()}-{distractors}-{idx:02d}"
    code = f"{rng.randrange(10000, 99999)}"
    n_lines = 12 if n_tok == 2048 else 24
    words = ["market", "station", "library", "warehouse", "factory"]
    lines = [f"Ledger line {i:04d}: {rng.choice(words)} shipped {rng.randrange(100, 999)} parcels."
             for i in range(n_lines)]
    for d in range(distractors):
        lines.insert(rng.randrange(len(lines)), f"Record: access code for CASE-X{d} is {rng.randrange(10000, 99999)}.")
    ev = f"IMPORTANT RECORD: access code for {cid} is {code}."
    at = {"start": 1, "middle": len(lines) // 2, "end": len(lines) - 1}[position]
    lines.insert(at, ev)
    body = "\n".join(lines)
    text = body + f"\nQUESTION_BEGIN\nWhat is the access code for {cid}? Reply with only five digits."
    s = text.index(ev)
    return {"id": f"KV-{n_tok}-{position}-{distractors}-{idx:02d}", "user_text": text, "code": code,
            "position": position, "distractors": distractors, "target_tokens": n_tok, "seed": idx,
            "evidence_text": ev, "evidence_char_start": s, "evidence_char_end": s + len(ev)}


def make_data_root(root):
    root = Path(root)
    if (root / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz").exists():
        return root
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "scripts" / "mqar_generator.py").write_text(SMOKE_GENERATOR)
    ns = {}
    exec(SMOKE_GENERATOR, ns)
    for split, n in (("test", 32), ("development", 16)):
        rows = [ns["make_example"](split, k, r, i) for r in C.B_REGIMES for k in C.B_KS for i in range(n)]
        _save(root / "data" / "mqar" / f"mqar_{split}.jsonl.gz", rows)
    rng = random.Random(0)
    cases = [_kv_case(rng, n, p, d, 0) for n in (2048, 4096) for p in ("start", "middle", "end") for d in (0, 2, 8)]
    _save(root / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz", cases)
    return root


class CharTokenizer:
    """One token per character (ids 3..511); offsets are exact character spans."""
    eos_token_id = 0

    def _ids(self, text):
        return [3 + (ord(c) % (VOCAB - 3)) for c in text]

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
        s = "<|im_start|>system\nsmoke<|im_end|>\n" + "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        if add_generation_prompt:
            s += "<|im_start|>assistant\n"
        return self._ids(s) if tokenize else s

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": self._ids(text)}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def encode(self, text, add_special_tokens=False):
        return self._ids(text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(48 + (i % 10)) if i >= 3 else "" for i in ids)


def make_kv_model(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                      tie_word_embeddings=True, eos_token_id=0, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).to(torch.float16).eval()
    model.generation_config.eos_token_id = 0
    model.generation_config.pad_token_id = 0
    for p in model.parameters():
        p.requires_grad_(False)
    return model, CharTokenizer()


def smoke_overrides():
    """Nothing else to override: the smoke data uses the real case-ID scheme."""
    return None
