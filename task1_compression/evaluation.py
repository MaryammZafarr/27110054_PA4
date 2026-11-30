"""Quality evaluation shared by every condition: perplexity suites, C4 calibration/dev NLL,
zero-shot HellaSwag (lm-evaluation-harness conventions) and fixed greedy continuations."""
from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F

from . import config as C

HELLASWAG_TASK_VERSION = "lm-eval-harness `hellaswag` v1.0 formatting (activity_label: ctx_a ctx_b.capitalize()), zero-shot"


# ----------------------------------------------------------------------------- perplexity
@torch.no_grad()
def window_nll(model, windows, device):
    """Each window is evaluated independently (no state carried across windows).
    Targets are token_ids[a:b] predicted from the preceding tokens; the first token is context only."""
    out = []
    for w in windows:
        ids = torch.tensor(w["token_ids"], device=device)[None]
        a, b = w["score_target_offsets"]
        logits = model(ids, use_cache=False).logits[0, a - 1:b - 1].float()
        nll = F.cross_entropy(logits, ids[0, a:b], reduction="sum").item()
        assert b - a == w["scored_tokens"]
        out.append({"nll_sum": nll, "n": b - a, "finite": math.isfinite(nll)})
    return out


def pooled(per_window):
    n = sum(x["n"] for x in per_window)
    s = sum(x["nll_sum"] for x in per_window)
    return {"N_scored_tokens": n, "mean_nll": s / n, "ppl": math.exp(s / n),
            "all_finite": all(x["finite"] for x in per_window)}


@torch.no_grad()
def sequence_nll(model, ids, device, batch=4):
    """Mean next-token NLL over full 512-token C4 sequences (calibration or development split)."""
    total, n = 0.0, 0
    per_seq = []
    for i in range(0, ids.shape[0], batch):
        x = ids[i:i + batch].to(device)
        logits = model(x, use_cache=False).logits
        for j in range(x.shape[0]):
            s = F.cross_entropy(logits[j, :-1].float(), x[j, 1:], reduction="sum").item()
            per_seq.append(s)
            total += s
            n += x.shape[1] - 1
    return {"mean_nll": total / n, "ppl": math.exp(total / n), "N_scored_tokens": n, "per_sequence_nll_sum": per_seq}


# ----------------------------------------------------------------------------- HellaSwag
def hs_preprocess(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def hs_doc(example):
    ctx = example["ctx_a"] + " " + example["ctx_b"].capitalize()
    return {
        "query": hs_preprocess(example["activity_label"] + ": " + ctx),
        "choices": [hs_preprocess(e) for e in example["endings"]],
        "gold": int(example["label"]),
    }


def encode_pair(tok, context, continuation):
    """lm-eval `_encode_pair`: move trailing context spaces onto the continuation, then split
    the joint encoding at the context length."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


@torch.no_grad()
def hellaswag(model, tok, rows, device, n_examples, examples_per_batch=4):
    """Zero-shot scoring of all four endings by conditional log-likelihood.
    acc: argmax of summed log-prob; acc_norm: argmax of log-prob / character length of the ending."""
    results = []
    reqs = []
    for r in rows[:n_examples]:
        d = hs_doc(r["example"])
        for c_idx, choice in enumerate(d["choices"]):
            ctx, cont = encode_pair(tok, d["query"], " " + choice)
            reqs.append((r["order"], c_idx, ctx, cont, len(choice), d["gold"]))
    per_ex = {}
    step = 4 * examples_per_batch
    for i in range(0, len(reqs), step):
        chunk = reqs[i:i + step]
        seqs = [(ctx + cont)[:-1] for _, _, ctx, cont, _, _ in chunk]   # last token is never an input
        L = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), L, dtype=torch.long)
        m = torch.zeros(len(seqs), L, dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, :len(s)] = torch.tensor(s)
            m[j, :len(s)] = 1
        logits = model(x.to(device), attention_mask=m.to(device), use_cache=False).logits
        for j, (order, c_idx, ctx, cont, nchar, gold) in enumerate(chunk):
            start = len(ctx) - 1
            lp = F.log_softmax(logits[j, start:start + len(cont)].float(), -1)
            tgt = torch.tensor(cont, device=lp.device)
            ll = lp.gather(1, tgt[:, None]).sum().item()
            greedy = bool((lp.argmax(-1) == tgt).all().item())
            e = per_ex.setdefault(order, {"order": order, "gold": gold, "ll": [None] * 4, "nchar": [None] * 4,
                                          "ntok": [None] * 4, "greedy": [None] * 4})
            e["ll"][c_idx], e["nchar"][c_idx], e["ntok"][c_idx], e["greedy"][c_idx] = ll, nchar, len(cont), greedy
    for order in sorted(per_ex):
        e = per_ex[order]
        e["pred"] = int(max(range(4), key=lambda k: e["ll"][k]))
        e["pred_norm"] = int(max(range(4), key=lambda k: e["ll"][k] / e["nchar"][k]))
        e["correct"] = int(e["pred"] == e["gold"])
        e["correct_norm"] = int(e["pred_norm"] == e["gold"])
        results.append(e)
    n = len(results)
    summary = {
        "n_examples": n,
        "acc": sum(e["correct"] for e in results) / n,
        "acc_norm": sum(e["correct_norm"] for e in results) / n,
        "task_version": HELLASWAG_TASK_VERSION,
    }
    if n > C.HS_DIAG:   # also report the diagnostic subset so every condition is comparable on it
        sub = results[:C.HS_DIAG]
        summary["diag512_acc"] = sum(e["correct"] for e in sub) / len(sub)
        summary["diag512_acc_norm"] = sum(e["correct_norm"] for e in sub) / len(sub)
    else:
        summary["diag512_acc"], summary["diag512_acc_norm"] = summary["acc"], summary["acc_norm"]
    return summary, results


# ----------------------------------------------------------------------------- continuations
@torch.no_grad()
def continuations(model, tok, device, prompts=C.CONTINUATION_PROMPTS, n_tokens=C.CONTINUATION_TOKENS):
    out = []
    for p in prompts:
        ids = torch.tensor(tok(p, add_special_tokens=False)["input_ids"], device=device)[None]
        past, gen, cur = None, [], ids
        for _ in range(n_tokens):
            o = model(cur, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[0, -1].float().argmax().item()
            gen.append(nxt)
            cur = torch.tensor([[nxt]], device=device)
        out.append({"prompt": p, "continuation": tok.decode(gen), "token_ids": gen})
    return out
