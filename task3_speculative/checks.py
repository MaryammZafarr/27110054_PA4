"""Sampler correctness evidence: Markov-toy joint-distribution chi-square tests (correct sampler, negative
controls), toy edge cases (variable gamma, truncation, EOS, one-token / fully accepted rounds), and real-model
cache checks (split prefill, cache positions after rollback, verification logits vs a no-cache forward,
left-padding equivalence), a real-model two-token joint test, tokenizer agreement and LoRA merge error.
"""
from __future__ import annotations

import collections
import math

import torch
from scipy.stats import chisquare

from . import config as C
from .lm import HFLM, full_logits, generate_batch, generate_one, make_gen, probs_from_logits
from .spec_sampler import MarkovLM, markov_joint, markov_tables, speculative_generate


# ---------------------------------------------------------------------------------------------- Markov toy
def _toy_counts(T, D, gamma, n, seed, cap, residual="positive", eos=None, fault=None):
    old = C.EOS_IDS
    C.EOS_IDS = (eos,) if eos is not None else (-1,)
    try:
        tl, dl = MarkovLM(T), MarkovLM(D)
        gen = make_gen(seed, torch.device("cpu"))
        cnt = collections.Counter()
        agg = collections.Counter()
        for _ in range(n):
            r = speculative_generate(tl, dl, [0, 1], gamma, cap, gen, residual=residual, keep_rounds=False,
                                     _fault=fault)
            cnt[tuple(r["tokens"])] += 1
            for k in ("proposed", "examined", "accepted", "rounds", "bonus", "residual_samples", "one_token_rounds",
                      "full_accept_rounds"):
                agg[k] += r["stats"][k]
        return cnt, dict(agg)
    finally:
        C.EOS_IDS = old


def chi2_against_exact(cnt, exact, n):
    keys = sorted(exact)
    obs = [cnt.get(k, 0) for k in keys]
    tot = sum(exact.values())                                   # renormalise float32 table products to sum 1
    exp = [exact[k] / tot * n for k in keys]
    extra = sum(v for k, v in cnt.items() if k not in exact)
    stat, p = chisquare(obs, exp)
    return {"chi2": float(stat), "dof": len(keys) - 1, "p_value": float(p), "min_expected": min(exp),
            "n_categories": len(keys), "impossible_sequences": extra,
            "rejected_at_0.01": bool(p < C.CHI2_ALPHA or extra > 0),
            "joint": [{"seq": list(k), "exact_p": exact[k], "empirical_p": cnt.get(k, 0) / n} for k in keys]}


def markov_chi2():
    """p.13 step 1: 100,000 fixed-seed length-3 sequences, Pearson chi-square, correct vs residual := p."""
    T, D = markov_tables(C.SEED), markov_tables(C.SEED + 1)
    exact = markov_joint(T, [0, 1], C.MARKOV_LEN)
    draft_exact = markov_joint(D, [0, 1], C.MARKOV_LEN)
    res = {"setup": {"symbols": C.MARKOV_SYMBOLS, "order": 2, "length": C.MARKOV_LEN, "prefix": [0, 1],
                     "n_sequences": C.MARKOV_N, "target_table_seed": C.SEED, "draft_table_seed": C.SEED + 1,
                     "floor": C.MARKOV_FLOOR, "alpha": C.CHI2_ALPHA,
                     "tv_target_vs_draft_joint": 0.5 * sum(abs(exact[k] - draft_exact.get(k, 0)) for k in exact),
                     "target_table": T.exp().tolist(), "draft_table": D.exp().tolist()},
           "runs": []}
    configs = [("correct", g, "positive", None) for g in C.MARKOV_GAMMAS]
    configs += [("negative_residual_is_p", C.MARKOV_GAMMAS[0], "p", None),
                ("negative_no_target_rollback", C.MARKOV_GAMMAS[0], "positive", "no_target_rollback")]
    for i, (name, g, resid, fault) in enumerate(configs):
        cnt, agg = _toy_counts(T, D, g, C.MARKOV_N, C.SEED + 100 + i, C.MARKOV_LEN, resid, fault=fault)
        r = chi2_against_exact(cnt, exact, C.MARKOV_N)
        r.update(sampler=name, gamma=g, seed=C.SEED + 100 + i, counters=agg,
                 acceptance_examined=agg["accepted"] / max(agg["examined"], 1))
        res["runs"].append(r)
    res["pass"] = (all(not r["rejected_at_0.01"] for r in res["runs"] if r["sampler"] == "correct")
                   and all(r["rejected_at_0.01"] for r in res["runs"] if r["sampler"] != "correct")
                   and all(r["min_expected"] >= 10 for r in res["runs"]))
    return res


def toy_edge_cases(n=20000):
    """Variable gamma, final-token truncation, EOS, one-token rounds and fully accepted rounds on the toy."""
    T, D = markov_tables(C.SEED), markov_tables(C.SEED + 1)
    out = []
    for g in (1, 3, 5):                                            # variable proposal lengths
        cnt, agg = _toy_counts(T, D, g, n, 7 + g, 3)
        r = chi2_against_exact(cnt, markov_joint(T, [0, 1], 3), n)
        out.append(dict(check=f"gamma={g}", p_value=r["p_value"], rejected=r["rejected_at_0.01"], counters=agg))
    cnt, agg = _toy_counts(T, D, 4, n, 11, 2)                      # cap 2 < gamma + 1: truncation + g=0 rounds
    r = chi2_against_exact(cnt, markov_joint(T, [0, 1], 2), n)
    out.append(dict(check="cap=2,gamma=4 (final-token truncation)", p_value=r["p_value"],
                    rejected=r["rejected_at_0.01"], all_lengths_equal_cap=all(len(k) == 2 for k in cnt),
                    counters=agg))
    cnt, agg = _toy_counts(T, D, 2, n, 12, 4)                      # cap 4, gamma 2: a one-token final round
    r = chi2_against_exact(cnt, markov_joint(T, [0, 1], 4), n)
    out.append(dict(check="cap=4,gamma=2 (one-token rounds)", p_value=r["p_value"], rejected=r["rejected_at_0.01"],
                    one_token_rounds=agg["one_token_rounds"], counters=agg))
    cnt, agg = _toy_counts(T, T, 3, n, 13, 3)                      # draft == target: every round fully accepted
    r = chi2_against_exact(cnt, markov_joint(T, [0, 1], 3), n)
    out.append(dict(check="draft == target (fully accepted rounds, bonus path)", p_value=r["p_value"],
                    rejected=r["rejected_at_0.01"], acceptance=agg["accepted"] / max(agg["examined"], 1),
                    full_accept_rounds=agg["full_accept_rounds"], rounds=agg["rounds"], counters=agg))
    k4 = markov_tables(C.SEED + 7, k=4)                             # symbol 3 = EOS: variable-length outputs
    d4 = markov_tables(C.SEED + 8, k=4)
    cnt, agg = _toy_counts(k4, d4, 3, n, 14, 4, eos=3)
    r = chi2_against_exact(cnt, markov_joint(k4, [0, 1], 4, eos=3), n)
    out.append(dict(check="EOS symbol (sequences stop at EOS, cap 4)", p_value=r["p_value"],
                    rejected=r["rejected_at_0.01"], n_categories=r["n_categories"],
                    eos_terminated=sum(v for k, v in cnt.items() if k and k[-1] == 3) / n, counters=agg))
    ok = (all(not c["rejected"] for c in out) and out[3]["all_lengths_equal_cap"] and out[4]["one_token_rounds"] > 0
          and out[5]["acceptance"] == 1.0)
    return {"n_per_check": n, "checks": out, "pass": bool(ok)}


# ---------------------------------------------------------------------------------------------- exact enumeration
def _rows64(table):
    """FP64 next-token rows of a Markov log-table, renormalised (the FP32 table rows sum to 1 only to ~1e-7)."""
    p = table.double().exp()
    return p / p.sum(-1, keepdim=True)


def _next(rows, ctx):
    return rows[ctx[-2] if len(ctx) >= 2 else 0, ctx[-1]]


def spec_enumerate(T, D, prefix, gamma, cap, residual="positive"):
    """Exact output distribution of `speculative_generate` on the Markov toy, with no random numbers.

    Every branch of a round is enumerated with its probability: the g = min(gamma, cap - emitted - 1) draft
    proposals (prob. prod q), acceptance of d_i with prob. min(1, p/q) (u * q < p, u ~ U[0,1)), the first
    rejection followed by a draw from the normalised residual [p - q]_+ (or p itself for `residual="p"`, the
    negative control), and the bonus draw from p after full acceptance. Rounds recurse until `cap` tokens.
    EOS is not used (all 3 symbols are ordinary tokens), as in the chi-square configuration.
    """
    P, Q = _rows64(T), _rows64(D)
    out = {}
    branches = [0]

    def emit(ctx, emitted, prob):
        if len(emitted) == cap:
            out[tuple(emitted)] = out.get(tuple(emitted), 0.0) + prob
            branches[0] += 1
            return
        g = min(gamma, cap - len(emitted) - 1)
        propose(ctx, emitted, prob, g, [])

    def propose(ctx, emitted, prob, g, props):
        if len(props) < g:
            q = _next(Q, ctx + props)
            for x in range(q.numel()):
                propose(ctx, emitted, prob * float(q[x]), g, props + [x])
            return
        verify(ctx, emitted, prob, props, 0)

    def verify(ctx, emitted, prob, props, i):
        p = _next(P, ctx + props[:i])
        if i == len(props):                                   # all accepted (or g == 0): bonus token from p
            for y in range(p.numel()):
                emit(ctx + props + [y], emitted + props + [y], prob * float(p[y]))
            return
        q = _next(Q, ctx + props[:i])
        x = props[i]
        a = min(1.0, float(p[x]) / float(q[x]))
        if a > 0:
            verify(ctx, emitted, prob * a, props, i + 1)
        if a < 1:
            r = p if residual == "p" else (p - q).clamp(min=0.0)
            if float(r.sum()) <= 0.0:
                r = p
            r = r / r.sum()
            for y in range(r.numel()):
                if float(r[y]) > 0:
                    acc = props[:i] + [y]
                    emit(ctx + acc, emitted + acc, prob * (1 - a) * float(r[y]))

    emit(list(prefix), [], 1.0)
    return out, branches[0]


def _joint64(T, prefix, length):
    P = _rows64(T)
    out = {}

    def rec(ctx, seq, prob):
        if len(seq) == length:
            out[tuple(seq)] = prob
            return
        row = _next(P, ctx)
        for x in range(row.numel()):
            rec(ctx + [x], seq + [x], prob * float(row[x]))

    rec(list(prefix), [], 1.0)
    return out


def markov_exact_enumeration(lengths=(3, 5)):
    """Deterministic exactness check: enumerated speculative joint vs exact target joint (FP64), correct
    sampler at every gamma in MARKOV_GAMMAS, and the residual := p negative control. Length 3 is the
    chi-square configuration (27 sequences); with cap 3 the first round proposes min(gamma, 2) tokens, so
    gamma = 2 and 4 coincide there, and length 5 (243 sequences) is added so that gamma = 4 is exercised."""
    T, D = markov_tables(C.SEED), markov_tables(C.SEED + 1)
    prefix = [0, 1]
    runs = []
    for L in lengths:
        exact = _joint64(T, prefix, L)
        configs = [("correct", g, "positive") for g in C.MARKOV_GAMMAS] + \
                  [("negative_residual_is_p", g, "p") for g in C.MARKOV_GAMMAS]
        for name, g, resid in configs:
            dist, nb = spec_enumerate(T, D, prefix, g, L, residual=resid)
            keys = sorted(set(exact) | set(dist))
            diffs = [abs(dist.get(k, 0.0) - exact.get(k, 0.0)) for k in keys]
            row = {"sampler": name, "gamma": g, "length": L, "n_sequences": len(exact),
                   "n_branches": nb, "total_probability": sum(dist.values()),
                   "max_abs_diff": max(diffs), "tv": 0.5 * sum(diffs),
                   "first_round_proposals": min(g, L - 1)}
            if L == 3:
                row["joint"] = [{"seq": list(k), "target_p": exact.get(k, 0.0), "spec_p": dist.get(k, 0.0),
                                 "abs_diff": abs(dist.get(k, 0.0) - exact.get(k, 0.0))} for k in keys]
            runs.append(row)
    tol = 1e-12
    ok = (all(r["max_abs_diff"] < tol for r in runs if r["sampler"] == "correct")
          and all(r["max_abs_diff"] > 1e-6 for r in runs if r["sampler"] != "correct"))
    return {"method": "exhaustive enumeration of every sampler branch with its exact probability (FP64, no "
                      "random numbers); target/draft rows are the chi-square tables (seeds 6304/6305), "
                      "renormalised in FP64",
            "prefix": prefix, "tolerance": tol, "pass": ok, "runs": runs}


def markov_chi2_extra_seeds(fixed):
    """DIAGNOSTIC ONLY, added after launch 1: the gamma = 4 chi-square configuration re-run with the seeds in
    MARKOV_DIAG_SEEDS (fixed before running), pooled, and a gamma = 2 re-run of the pipeline's gamma = 4 seed.
    It does not replace the pre-specified fixed-seed result in `markov_chi2.json` (`fixed`)."""
    from scipy.stats import kstest
    T, D = markov_tables(C.SEED), markov_tables(C.SEED + 1)
    exact = markov_joint(T, [0, 1], C.MARKOV_LEN)
    g4 = max(C.MARKOV_GAMMAS)
    runs, pooled = [], collections.Counter()
    for s in C.MARKOV_DIAG_SEEDS:
        cnt, agg = _toy_counts(T, D, g4, C.MARKOV_N, s, C.MARKOV_LEN)
        pooled.update(cnt)
        r = chi2_against_exact(cnt, exact, C.MARKOV_N)
        r.update(sampler="correct", gamma=g4, seed=s, counters=agg)
        runs.append(r)
    pr = chi2_against_exact(pooled, exact, C.MARKOV_N * len(runs))
    pr.update(n=C.MARKOV_N * len(runs))
    ps = [r["p_value"] for r in runs]
    ks = kstest(ps, "uniform")
    ref = next(r for r in fixed["runs"] if r["sampler"] == "correct" and r["gamma"] == g4)
    cnt2, _ = _toy_counts(T, D, min(C.MARKOV_GAMMAS), C.MARKOV_N, ref["seed"], C.MARKOV_LEN)
    ref_cnt = {tuple(j["seq"]): round(j["empirical_p"] * C.MARKOV_N) for j in ref["joint"]}
    same = all(cnt2.get(k, 0) == v for k, v in ref_cnt.items()) and sum(cnt2.values()) == sum(ref_cnt.values())
    return {"label": "DIAGNOSTIC ONLY - not a replacement for the pre-specified fixed-seed test in markov_chi2.json, "
                     "whose gamma = 4 rejection stands as reported",
            "added": "after launch 1, at the user's request; seeds fixed before running",
            "config": {"gamma": g4, "n_per_seed": C.MARKOV_N, "length": C.MARKOV_LEN, "seeds": list(C.MARKOV_DIAG_SEEDS)},
            "fixed_seed_result": {"seed": ref["seed"], "chi2": ref["chi2"], "p_value": ref["p_value"],
                                  "rejected_at_0.01": ref["rejected_at_0.01"]},
            "runs": runs,
            "summary": {"rejected_at_0.01": sum(r["rejected_at_0.01"] for r in runs), "n_seeds": len(runs),
                        "p_values": ps, "ks_uniform_stat": float(ks.statistic), "ks_uniform_p": float(ks.pvalue),
                        "pooled": pr},
            "gamma_equivalence": {
                "note": f"with length {C.MARKOV_LEN} the first round proposes min(gamma, {C.MARKOV_LEN - 1}) tokens, so "
                        f"gamma = {min(C.MARKOV_GAMMAS)} and {g4} take identical branches; re-running seed {ref['seed']} "
                        f"at gamma = {min(C.MARKOV_GAMMAS)} reproduces the gamma = {g4} counts exactly",
                "seed": ref["seed"], "identical_counts": same,
                "p_value_gamma_small": chi2_against_exact(cnt2, exact, C.MARKOV_N)["p_value"]}}


# ---------------------------------------------------------------------------------------------- real models
@torch.no_grad()
def real_model_cache(target, draft, prompts, device):
    """Split prefill, cache positions after crop, verification logits vs full forward, padding equivalence."""
    res = {"split_prefill": [], "crop_refeed": [], "verify_vs_full_forward": [], "padding": None}
    for p in prompts:
        ids = p["ids"]
        for name, model in (("target", target), ("draft", draft)):
            full = full_logits(model, ids, keep=1)[-1]
            lm = HFLM(model)
            lm.prefill(ids[:-1])
            split = lm.step(ids[-1:])[-1]
            h = len(ids) // 2
            lm.prefill(ids[:h])
            lm.step(ids[h:-1])
            chunk = lm.step(ids[-1:])[-1]
            res["split_prefill"].append(dict(prompt_id=p["id"], model=name,
                                             max_abs_logit_diff_split=float((full - split).abs().max()),
                                             max_abs_logit_diff_chunked=float((full - chunk).abs().max()),
                                             argmax_agree=bool(full.argmax() == split.argmax() == chunk.argmax())))
            lm.prefill(ids)                                        # crop and re-feed must equal a fresh forward
            lm.step([ids[-1], ids[-2], ids[-1]])
            lm.crop(len(ids))
            refeed = lm.step([ids[-1]])[-1]
            fresh = full_logits(model, ids + [ids[-1]], keep=1)[-1]
            res["crop_refeed"].append(dict(prompt_id=p["id"], model=name, cache_len_ok=lm.n == len(ids) + 1,
                                           max_abs_logit_diff=float((refeed - fresh).abs().max())))
        # every verification pass of a real speculative run against a no-cache forward of the same tokens
        diffs, hist = [], {"seq": list(ids)}

        def hook(tlm, n0, fed, lp):
            ref = full_logits(target, hist["seq"][:n0] + fed, keep=len(fed))
            diffs.append(float((torch.log_softmax(ref, -1) - torch.log_softmax(lp, -1)).abs().max()))

        r = speculative_generate(HFLM(target), HFLM(draft), ids, max(C.GAMMAS), min(C.SPEC_CAP, 48),
                                 make_gen(C.SEED, device), on_verify=hook, _history=hist)
        res["verify_vs_full_forward"].append(dict(prompt_id=p["id"], rounds=len(diffs),
                                                  max_abs_logprob_diff=max(diffs) if diffs else None,
                                                  mean_abs_logprob_diff_max=sum(diffs) / len(diffs) if diffs else None,
                                                  output_tokens=len(r["tokens"])))
    # left-padded batch vs unpadded single forward (batched sampler used for pool / dev bank / quality)
    seqs = [p["ids"] for p in prompts]
    single = [full_logits(target, s, keep=1)[-1] for s in seqs]
    L = max(map(len, seqs))
    pad = C.EOS_IDS[0]
    x = torch.tensor([[pad] * (L - len(s)) + s for s in seqs], device=device)
    m = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=device)
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    out = target(input_ids=x, attention_mask=m, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    res["padding"] = dict(max_abs_logit_diff=max(float((out[i] - single[i]).abs().max()) for i in range(len(seqs))),
                          argmax_agree=all(bool(out[i].argmax() == single[i].argmax()) for i in range(len(seqs))),
                          n_prompts=len(seqs), padded_len=L)
    return res


@torch.no_grad()
def real_exactness(target, draft, prompts, device):
    """Two-token joint check on real models: spec (gamma 4, cap 2) and target-only vs exact target probabilities.

    Exact P(x1, x2) for the top-K first tokens and their top-K second tokens; remaining mass is one category.
    Categories with expected count < 5 are merged into the remainder.
    """
    out = []
    for p in prompts:
        ids = p["ids"]
        p1 = probs_from_logits(full_logits(target, ids, keep=1)[-1])
        top1 = torch.topk(p1, C.REAL_EXACT_TOPK)
        exact = {}
        for a, pa in zip(top1.indices.tolist(), top1.values.tolist()):
            p2 = probs_from_logits(full_logits(target, ids + [a], keep=1)[-1])
            t2 = torch.topk(p2, C.REAL_EXACT_TOPK)
            for b, pb in zip(t2.indices.tolist(), t2.values.tolist()):
                exact[(a, b)] = pa * pb
        n = C.REAL_EXACT_N
        keep = dict(sorted(((k, v) for k, v in exact.items() if v * n >= 5), key=lambda kv: -kv[1]))
        while keep and (1.0 - sum(keep.values())) * n < 5:      # remainder category needs expected count >= 5
            keep.pop(min(keep, key=keep.get))
        rest = 1.0 - sum(keep.values())
        row = {"prompt_id": p["id"], "n": n, "n_categories": len(keep) + 1, "rest_probability": rest,
               "exact_top_pairs": [{"pair": list(k), "p": v} for k, v in keep.items()]}
        for name in ("spec_gamma4", "target_only"):
            gen = make_gen(C.SEED + (0 if name == "spec_gamma4" else 1), device)
            tl, dl = HFLM(target), HFLM(draft)
            cnt = collections.Counter()
            for _ in range(n):
                if name == "spec_gamma4":
                    toks = speculative_generate(tl, dl, ids, 4, 2, gen, ignore_eos=True, keep_rounds=False)["tokens"]
                else:
                    toks = generate_one(tl, ids, 2, gen, ignore_eos=True)["tokens"]
                k = tuple(toks)
                cnt[k if k in keep else "rest"] += 1
            obs = [cnt.get(k, 0) for k in keep] + [cnt.get("rest", 0)]
            exp = [keep[k] * n for k in keep] + [rest * n]
            exp = [e * sum(obs) / sum(exp) for e in exp]
            if len(obs) < 2 or min(exp) < 5:                    # too few categories for a chi-square test
                stat, pv = float("nan"), None
            else:
                stat, pv = chisquare(obs, exp)
            row[name] = {"chi2": float(stat), "p_value": None if pv is None else float(pv),
                         "rejected_at_0.01": None if pv is None else bool(pv < C.CHI2_ALPHA),
                         "observed": obs, "expected": exp}
        out.append(row)
    return out


def tokenizer_agreement(tok_t, tok_d, texts, chat_fn):
    rows = []
    for s in texts:
        a, b = tok_t.encode(s), tok_d.encode(s)
        ca, cb = chat_fn(tok_t, s), chat_fn(tok_d, s)
        rows.append({"text": s, "ids_equal": a == b, "chat_ids_equal": ca == cb, "n_chat_ids": len(ca)})
    eos_t = {tok_t.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")} if hasattr(
        tok_t, "convert_tokens_to_ids") else set()
    return {"rows": rows, "all_equal": all(r["ids_equal"] and r["chat_ids_equal"] for r in rows),
            "eos_ids_config": list(C.EOS_IDS), "eos_ids_from_tokenizer": sorted(eos_t)}


@torch.no_grad()
def merge_error(unmerged, merged, prompts):
    """Logits of the LoRA-wrapped FP16 student (autocast) vs the merged FP16 student on the same prompts."""
    rows = []
    for p in prompts:
        a = full_logits(unmerged, p["ids"], autocast=True)
        b = full_logits(merged, p["ids"])
        la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        rows.append({"prompt_id": p["id"], "positions": a.shape[0], "max_abs_logit_diff": float((a - b).abs().max()),
                     "mean_abs_logit_diff": float((a - b).abs().mean()),
                     "max_abs_logprob_diff": float((la - lb).abs().max()),
                     "argmax_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
                     "mean_kl_unmerged_merged": float((la.exp() * (la - lb)).sum(-1).mean())})
    return rows
