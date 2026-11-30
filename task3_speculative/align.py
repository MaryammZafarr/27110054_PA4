"""Distribution alignment on fixed prefix banks: forward KL, reverse KL, TV, greedy agreement, 1 - TV.

All records of one (bank, prompt) are prefixes of a single saved response, so one no-cache forward over
prompt + longest prefix gives every needed position: position p (predicting response token p) reads the
logits after prompt + response[:p-1]. Every draft is evaluated on exactly the same records; the per-record
rows are the token-weighted unit (one row = one supervised position).
"""
from __future__ import annotations

import torch

from . import config as C
from .data import position_bin
from .lm import full_logits


def group_by_prompt(records):
    out = {}
    for r in records:
        out.setdefault((r["bank"], r["prompt_id"]), []).append(r)
    for recs in out.values():
        longest = max(recs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
        for r in recs:
            assert longest[: len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"], \
                "bank records of one prompt are not prefixes of one response"
    return out


@torch.no_grad()
def position_logprobs(model, prompt_ids, recs):
    longest = max(recs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
    lg = full_logits(model, prompt_ids + longest, keep=len(longest) + 1)       # rows: after prompt, ..., after longest
    idx = torch.tensor([r["position"] - 1 for r in recs], device=lg.device)
    return torch.log_softmax(lg.index_select(0, idx) / C.TEMPERATURE, -1)


def metrics(lp, lq):
    """Rows of target log-probs lp and draft log-probs lq -> per-position metric tensors (FP32)."""
    p, q = lp.exp(), lq.exp()
    tv = 0.5 * (p - q).abs().sum(-1)
    return {"fkl": (p * (lp - lq)).sum(-1), "rkl": (q * (lq - lp)).sum(-1), "tv": tv, "exp_accept": 1 - tv,
            "greedy_agree": (lp.argmax(-1) == lq.argmax(-1)).float(), "target_entropy": -(p * lp).sum(-1),
            "min_sum": torch.minimum(p, q).sum(-1)}


def evaluate_bank(target, drafts, records, prompt_ids, extra=None):
    """Rows for every (record, draft). `drafts` = {name: model}; `prompt_ids` = {prompt_id: chat ids}."""
    rows = []
    for (bank, pid), recs in group_by_prompt(records).items():
        lp = position_logprobs(target, prompt_ids[pid], recs)
        t_top = lp.argmax(-1).tolist()
        for name, model in drafts.items():
            lq = position_logprobs(model, prompt_ids[pid], recs)
            m = {k: v.tolist() for k, v in metrics(lp, lq).items()}
            d_top = lq.argmax(-1).tolist()
            for i, r in enumerate(recs):
                rows.append(dict(bank=bank, prompt_id=pid, domain=r["domain"], workload=r["workload"],
                                 position=r["position"], bin=position_bin(r["position"]), draft=name,
                                 producing_checkpoint=r.get("producing_checkpoint"),
                                 target_top1=t_top[i], draft_top1=d_top[i],
                                 **{k: m[k][i] for k in m}, **(extra or {})))
    return rows
