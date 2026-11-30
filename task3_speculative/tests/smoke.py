"""Synthetic Task 3 data in the atml-pa4-datasets schemas, a character tokenizer and two tiny random Qwen2
models (target and draft share the vocabulary), so every stage runs on a CPU. Numbers produced are meaningless.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

VOCAB = 128
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def _short(split, family, i, rng):
    if family == 0:
        m = rng.choice(MONTHS)
        text = (f"Read this report date: {m} {rng.randrange(1, 28)}, 2021. Return only the month." if split != "shifted"
                else f"Which month is encoded in the date-field: 2025-{MONTHS.index(m) + 1:02d}-03? Answer with the full month name.")
        return text, m
    if family == 1:
        n = rng.randrange(10, 9999)
        return (f"Invoice: purchased {n} crates. How many crates were purchased? Give the integer." if split != "shifted"
                else f'JSON line {{"count": {n}}}. Give count as digits, nothing else.'), str(n)
    code = rng.choice(["PK", "DE", "US", "FR"])
    return (f"Shipping label: destination code {code}. Output the destination code." if split != "shifted"
            else f"Entry country_code={code}; timestamp=2021. Extract the two-letter code only."), code


def make_data_root(root):
    root = Path(root)
    sf = root / "data" / "short_form"
    if (sf / "short_test.jsonl").exists():
        return root
    sf.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    train = []
    for i in range(12):
        t, a = _short("train", i % 3, i, rng)
        train.append({"id": f"SHORT-train-{i:04d}", "input": t, "answer": a, "family": i % 3, "split": "train"})
    test = []
    for split in ("familiar", "shifted"):
        for i in range(3):
            t, a = _short(split, i % 3, i, rng)
            test.append({"id": f"SHORT-{split}-{i:04d}", "input": t, "answer": a, "family": i % 3, "split": split})
    for name, rows in (("short_train.jsonl", train), ("short_test.jsonl", test)):
        (sf / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def write_gsm8k(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)
    for split, n in (("train", 10), ("test", 6)):
        rows = []
        for i in range(n):
            a, b = rng.randrange(2, 50), rng.randrange(2, 50)
            pid = f"GSM8K-{i:04d}" if split == "test" else f"GSM8K-train-{i:04d}"
            rows.append({"id": pid, "order": i, "source_row_index": 1000 * (split == "test") + i,
                         "question": f"Sam has {a} apples and buys {b} more. How many apples now?",
                         "answer": f"{a}+{b}={a + b}\n#### {a + b}", "gold": str(a + b), "source_sha256": "smoke"})
        (data_dir / f"gsm8k_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class CharTokenizer:
    """One token per character (ids 2..127); ids 0, 1 are the two EOS tokens."""
    eos_token_id = 0

    def _ids(self, text):
        return [2 + (ord(c) % (VOCAB - 2)) for c in text]

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
        s = "<s>system\nsmoke</s>\n" + "".join(f"<s>{m['role']}\n{m['content']}</s>\n" for m in msgs)
        if add_generation_prompt:
            s += "<s>assistant\n"
        return self._ids(s) if tokenize else s

    def encode(self, text, add_special_tokens=False):
        return self._ids(text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(32 + (i - 2) % 95) for i in ids if i >= 2)


def make_model(kind):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed({"target": 1, "draft": 2}[kind])
    big = kind == "target"
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=64 if big else 32, intermediate_size=128 if big else 64,
                      num_hidden_layers=2 if big else 1, num_attention_heads=4 if big else 2, num_key_value_heads=2 if big else 1,
                      max_position_embeddings=1024, tie_word_embeddings=True, eos_token_id=0, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():                    # sharpen the random logits so drafts and targets are not uniform
        m.lm_head.weight.mul_(8.0)
    for p in m.parameters():
        p.requires_grad_(False)
    return m
