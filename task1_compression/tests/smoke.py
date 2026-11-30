"""Tiny random Qwen2 model + synthetic files in the locked-data schema, so the whole pipeline
can be exercised on a CPU without downloading anything. Numbers produced here are meaningless."""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

VOCAB = 512


class CharTokenizer:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + (ord(c) % (VOCAB - 1)) for c in text]}

    def decode(self, ids):
        return "".join(chr(32 + (i % 90)) for i in ids)


def _save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _windows(rng, source, quota=50000):
    out, scored, row = [], 0, 0
    while scored < quota:
        n = min(rng.randint(100, 511), quota - scored)
        out.append({"source": source, "source_row": row, "token_offset": 0,
                    "token_ids": [rng.randrange(1, VOCAB) for _ in range(n + 1)],
                    "score_target_offsets": [1, n + 1], "scored_tokens": n})
        scored += n
        row += 1
    return out


def make_data(root: Path):
    rng = random.Random(0)
    pub = root / "data" / "public_locked"
    if (pub / "hellaswag_val_locked.jsonl.gz").exists():
        return root
    seqs = [{"source_row": i, "token_offset": 0, "token_ids": [rng.randrange(1, VOCAB) for _ in range(512)]}
            for i in range(160)]
    _save(pub / "c4_calibration_locked.jsonl.gz", seqs[:128])
    _save(pub / "c4_development_locked.jsonl.gz", seqs[128:])
    _save(pub / "wikitext2_test_windows_locked.jsonl.gz", _windows(rng, "wikitext2_test"))
    _save(pub / "c4_validation_windows_locked.jsonl.gz", _windows(rng, "c4_validation"))
    words = "the a man woman dog runs jumps into water then quickly slowly ball [title] park".split()
    hs = []
    for i in range(2000):
        ex = {"activity_label": "Sport", "ctx_a": " ".join(rng.choices(words, k=8)),
              "ctx_b": " ".join(rng.choices(words, k=4)),
              "endings": [" ".join(rng.choices(words, k=rng.randint(3, 9))) for _ in range(4)],
              "label": str(rng.randrange(4))}
        hs.append({"order": i, "source_row_index": i, "example": ex})
    _save(pub / "hellaswag_val_locked.jsonl.gz", hs)
    return root


def make_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=128, intermediate_size=320, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=True, rms_norm_eps=1e-6)
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():   # give norms/biases non-trivial values so folding is really tested
        for layer in model.model.layers:
            layer.input_layernorm.weight.uniform_(0.5, 1.5)
            layer.post_attention_layernorm.weight.uniform_(0.5, 1.5)
            for p in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                p.bias.normal_(0, 0.02)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_smoke(root):
    root = Path(root)
    make_data(root)
    return make_model(), CharTokenizer(), root
