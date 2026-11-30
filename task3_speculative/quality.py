"""Standalone answer quality (the draft as a model, never via speculative outputs): T = 1 sampling with the
answer-appropriate caps (512 maths, 32 extraction), two repetitions with the same per-prompt seeds for every
model, scored by `data.score` (maths answer extraction; exact match and format compliance for extraction).
"""
from __future__ import annotations

from . import config as C
from .lm import generate_batch


def quality_seed(prompt, rep):
    return C.SEED + 7919 * prompt["index"] + 100003 * rep


def evaluate(model, name, prompts, tok, score_fn, rep, done, sink, autocast=False):
    for dom in ("math", "short"):
        ps = [p for p in prompts if p["domain"] == dom and (name, rep, p["id"]) not in done]
        bs = C.QUALITY_BATCH[dom]
        for i in range(0, len(ps), bs):
            chunk = ps[i:i + bs]
            outs = generate_batch(model, [p["ids"] for p in chunk], C.QUALITY_CAP[dom],
                                  [quality_seed(p, rep) for p in chunk], autocast=autocast)
            rows = []
            for p, o in zip(chunk, outs):
                text = tok.decode(o["tokens"], skip_special_tokens=True)
                rows.append(dict(model=name, rep=rep, prompt_id=p["id"], domain=dom, workload=p["workload"],
                                 seed=quality_seed(p, rep), cap=C.QUALITY_CAP[dom], n_tokens=len(o["tokens"]),
                                 termination=o["termination"], text=text, answer=p["answer"],
                                 **score_fn(p, text, o["termination"])))
            sink(rows)
