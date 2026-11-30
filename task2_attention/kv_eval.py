"""Part C: prompt encoding, per-prompt evaluation of the six cache configurations, C1 reference validation and
the C5 packed-cache codec benchmark.

Per prompt (identical for every policy):
  1. FP16 prefill of the pre-question context (shared; timed once).
  2. Question-aware scoring pass (only for policies that need it; timed as scoring cost).
  3. Compress the context cache (timed as compression/selection cost), giving the measured byte total.
  4. Run the identical question suffix on the compressed cache at its original positions (timed).
  5. Teacher-forced pass over the 5 gold code digits on a copy of the cache (NLL and KL vs FP16).
  6. Greedy decoding (<= 16 new tokens, timed) and the fixed 5-digit extractor.
"""
from __future__ import annotations

import copy
import re
import statistics
import time

import torch

from . import config as C
from . import kv_budget as KB
from . import kv_policies as KP
from . import kv_quant as KQ

CODE_RE = re.compile(r"(?<!\d)\d{5}(?!\d)")


def extract_code(text):
    m = CODE_RE.search(text)
    return m.group(0) if m else None


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def _peak_reset(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak(dev):
    return torch.cuda.max_memory_allocated() / 2**20 if torch.device(dev).type == "cuda" else None


def _alloc(dev):
    return torch.cuda.memory_allocated() / 2**20 if torch.device(dev).type == "cuda" else None


class Timer:
    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        _sync(self.dev)
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        _sync(self.dev)
        self.ms = 1000 * (time.perf_counter() - self.t)


# ----------------------------------------------------------------------------- prompt encoding
def encode_case(tok, case):
    """Chat-template the user message, split context / question suffix, map evidence chars to tokens."""
    msgs = [{"role": "user", "content": case["user_text"]}]
    chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    ref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    ref = list(ref["input_ids"] if isinstance(ref, dict) else ref)
    user_off = chat.index(case["user_text"])
    q_char = user_off + case["user_text"].index(C.C_QUESTION_MARKER)
    split = next(i for i, (a, b) in enumerate(offs) if a >= q_char)
    ev_s, ev_e = user_off + case["evidence_char_start"], user_off + case["evidence_char_end"]
    code_s = ev_s + case["evidence_text"].index(case["code"])
    code_e = code_s + len(case["code"])
    ev_tok = [i for i, (a, b) in enumerate(offs) if b > ev_s and a < ev_e]
    code_tok = [i for i, (a, b) in enumerate(offs) if b > code_s and a < code_e]
    assert ev_tok and max(ev_tok) < split, "evidence must lie in the context"
    return {"id": case["id"], "target_tokens": case["target_tokens"], "position": case["position"],
            "distractors": case["distractors"], "code": case["code"], "ids": ids, "n_tokens": len(ids),
            "n_context": split, "n_suffix": len(ids) - split, "boundary_straddles": offs[split - 1][1] > q_char,
            "retokenization_matches_chat_template": ids == ref, "evidence_tokens": ev_tok, "code_tokens": code_tok,
            "gold_ids": list(tok.encode(case["code"], add_special_tokens=False))}


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    s = set(e if isinstance(e, (list, tuple)) else [e])
    if tok.eos_token_id is not None:
        s.add(tok.eos_token_id)
    return s


@torch.no_grad()
def greedy(model, cache, first_logits, logical_pos, eos, max_new, stream=None):
    out, fed = [], 0
    nxt = int(first_logits.argmax())
    for _ in range(max_new):
        out.append(nxt)
        if nxt in eos or len(out) == max_new:
            break
        lg = KP.forward_tokens(model, torch.tensor([[nxt]], device=cache.layers[0].keys.device), cache, logical_pos)
        logical_pos += 1
        fed += 1
        if stream is not None:
            stream.update(cache)
        nxt = int(lg[0, -1].argmax())
    return out, fed


@torch.no_grad()
def teacher_forced(model, cache, first_logits, gold, logical_pos, stream=None):
    """log-probs (len(gold), V) of the gold digits given the (compressed) cache; consumes `cache`."""
    dev = first_logits.device
    lps = [torch.log_softmax(first_logits.float(), -1)]
    for j in range(len(gold) - 1):
        lg = KP.forward_tokens(model, torch.tensor([[gold[j]]], device=dev), cache, logical_pos + j)
        if stream is not None:
            stream.update(cache)
        lps.append(torch.log_softmax(lg[0, -1].float(), -1))
    return torch.stack(lps)


def model_dims(model):
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers, cfg.num_key_value_heads, hd


@torch.no_grad()
def run_case(model, tok, enc, eos, device, policies=C.C_POLICIES):
    n_layers, n_kv, hd = model_dims(model)
    ch = KB.channels(n_layers, n_kv, hd)
    ids = torch.tensor([enc["ids"]], device=device)
    L, s = enc["n_context"], enc["n_suffix"]
    ctx, suf = ids[:, :L], ids[:, L:]
    gold = enc["gold_ids"]
    _peak_reset(device)
    with Timer(device) as tp:
        cache0, _ = KP.prefill(model, ctx)
    prefill_peak = _peak(device)
    budget = KB.quant_bytes(L, 4, ch)      # = measured INT4 kivi packed size (asserted in apply_policy)
    scores, score_ms, score_diag = None, None, None
    if any(p in ("evict_question", "hybrid_int2") for p in policies):
        with Timer(device) as ts:
            scores, raw, score_diag = KP.question_scores(model, cache0, suf, L)
        score_ms = ts.ms
    ev, code_tok = set(enc["evidence_tokens"]), set(enc["code_tokens"])
    rows, ref_lp = [], None
    for policy in policies:
        _peak_reset(device)
        start_alloc = _alloc(device)
        with Timer(device) as tc:
            cache, info, stream = KP.apply_policy(policy, cache0, L, ch, budget, scores)
        if policy == "int4_kivi":
            assert info["compressed_bytes"] == budget, "budget must equal the measured INT4 kivi cache"
        with Timer(device) as tsuf:
            lg = KP.forward_tokens(model, suf, cache, L)
            if stream is not None:
                stream.update(cache)
        first = lg[0, -1].float()
        tf_lp = teacher_forced(model, KP.clone_cache(cache), first, gold, L + s, copy.deepcopy(stream))
        gold_t = torch.tensor(gold, device=device)
        tok_nll = -tf_lp[torch.arange(len(gold)), gold_t]
        if policy == "fp16_full":
            ref_lp = tf_lp
        kl = (ref_lp.exp() * (ref_lp - tf_lp)).sum(-1)
        with Timer(device) as tdec:
            out, fed = greedy(model, cache, first, L + s, eos, C.C_MAX_NEW, stream)
        text = tok.decode(out, skip_special_tokens=True)
        pred = extract_code(text)
        appended = s + fed
        shared = KB.fp16_bytes(appended, ch)
        if stream is not None:
            live = stream.live_bytes(cache)
        else:
            live = info["compressed_bytes"] + shared
        kept = set(info["kept"]) if policy.startswith("evict") else None
        hi = set(info.get("selected_fp16", [])) if policy == "hybrid_int2" else None
        row = {
            "id": enc["id"], "policy": policy, "target_tokens": enc["target_tokens"], "position": enc["position"],
            "distractors": enc["distractors"], "n_context": L, "n_suffix": s, "code": enc["code"],
            "generated_ids": out, "generated_text": text, "pred": pred, "correct": pred == enc["code"],
            "answer_nll_mean": float(tok_nll.mean()), "answer_nll_per_token": tok_nll.tolist(),
            "kl_first_token": float(kl[0]), "kl_teacher_forced_mean": float(kl.mean()),
            "kl_teacher_forced_per_token": kl.tolist(), "logits_finite": bool(torch.isfinite(first).all()),
            "bytes": {"budget": int(budget), "context_compressed": int(info["compressed_bytes"]),
                      "index": int(info["index_bytes"]), "fp16_full_context": int(info["fp16_full_bytes"]),
                      "frac_of_fp16": info["compressed_bytes"] / info["fp16_full_bytes"],
                      "shared_decode_fp16": int(shared), "n_appended_tokens": appended,
                      "total_live_end": int(live),
                      "working_cache_tensor_bytes_end": int(KP.tensor_bytes(cache))},
            "physical_cache_len": info["physical_len"],
            "timing_ms": {"prefill_shared": tp.ms, "score": score_ms if policy in ("evict_question", "hybrid_int2")
                          else 0.0, "compress": tc.ms, "suffix": tsuf.ms, "decode": tdec.ms,
                          "decode_per_token": tdec.ms / max(1, len(out)), "n_generated": len(out)},
            "memory_MiB": {"prefill_peak_allocated": prefill_peak, "start_allocated": start_alloc,
                           "peak_allocated": _peak(device)},
        }
        if kept is not None:
            row["evidence_retained_frac"] = len(ev & kept) / len(ev)
            row["code_tokens_retained_frac"] = len(code_tok & kept) / len(code_tok)
            row["n_kept"] = len(kept)
        if hi is not None:
            row["evidence_retained_frac"] = len(ev & hi) / len(ev)
            row["code_tokens_retained_frac"] = len(code_tok & hi) / len(code_tok)
            row["evidence_in_fp16_residual_frac"] = len(ev & set(info["residual_fp16"])) / len(ev)
            row["hybrid_plan"] = info["plan"]
        for k in ("recon_rel_err_k", "recon_rel_err_v", "pack_roundtrip_exact", "plan"):
            if k in info and k not in row:
                row[k] = info[k]
        if stream is not None:
            row["groups_quantized_during_decode"] = stream.groups_added_during_decode
        row["_selection"] = {"kept": info["kept"] if policy.startswith("evict") else None,
                             "selected_fp16": info.get("selected_fp16"), "residual_fp16": info.get("residual_fp16")}
        rows.append(row)
        del cache, stream
    extra = {"id": enc["id"], "scores_pooled": scores.cpu().tolist() if scores is not None else None,
             "score_diag": score_diag}
    del cache0
    return rows, extra


# ----------------------------------------------------------------------------- C1 validation
@torch.no_grad()
def c1_validate(model, tok, enc, eos, device):
    n_layers, n_kv, hd = model_dims(model)
    ch = KB.channels(n_layers, n_kv, hd)
    ids = torch.tensor([enc["ids"]], device=device)
    L, s = enc["n_context"], enc["n_suffix"]
    gold = enc["gold_ids"]
    rec = {"id": enc["id"], "n_context": L, "n_suffix": s}

    def cmp(a, b):
        a, b = a.float(), b.float()
        la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        return {"max_abs_logit_diff": float((a - b).abs().max()),
                "max_kl": float((la.exp() * (la - lb)).sum(-1).max()),
                "argmax_agree": bool((a.argmax(-1) == b.argmax(-1)).all()),
                "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all())}

    # (a) one full forward vs split prefill (context) -> suffix chunk -> token-by-token gold digits
    seq = torch.cat([ids, torch.tensor([gold[:-1]], device=device)], 1)
    full = model(seq, logits_to_keep=len(gold)).logits[0]
    cache, _ = KP.prefill(model, ids[:, :L])
    lg = KP.forward_tokens(model, ids[:, L:], cache, L)
    split = [lg[0, -1]]
    for j in range(len(gold) - 1):
        split.append(KP.forward_tokens(model, torch.tensor([[gold[j]]], device=device), cache, L + s + j)[0, -1])
    rec["full_vs_split"] = cmp(full, torch.stack(split))
    # (b) 100 % retention through the editing path reproduces ordinary generation
    gen = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=C.C_MAX_NEW, do_sample=False, top_p=None, top_k=None,
                         temperature=None, pad_token_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
    gen = gen[: next((i + 1 for i, t in enumerate(gen) if t in eos), len(gen))]
    cache0, _ = KP.prefill(model, ids[:, :L])
    idx = torch.arange(L, device=device)
    edited = KP.cache_from_tensors([l.keys.index_select(2, idx) for l in cache0.layers],
                                   [l.values.index_select(2, idx) for l in cache0.layers])
    lg_e = KP.forward_tokens(model, ids[:, L:], edited, L)
    out_e, _ = greedy(model, edited, lg_e[0, -1], L + s, eos, C.C_MAX_NEW)
    rec["generate_tokens"] = gen
    rec["edited_full_retention_tokens"] = out_e
    rec["full_retention_reproduces_generate"] = gen == out_e
    rec["full_retention_first_logits_vs_split"] = cmp(lg_e[0, -1:], split[0][None])
    # (c) eviction through the editing path == full forward with a 4-D mask hiding the evicted positions
    keep = sorted(set(range(C.C_SINK)) | set(range(L - C.C_RECENT, L)) | set(range(0, L, 2)))
    kidx = torch.tensor(keep, device=device)
    ev_cache = KP.cache_from_tensors([l.keys.index_select(2, kidx) for l in cache0.layers],
                                     [l.values.index_select(2, kidx) for l in cache0.layers])
    lg_ev = KP.forward_tokens(model, ids[:, L:], ev_cache, L, logits_to_keep=0)[0]
    Lt = L + s
    m = torch.ones(Lt, Lt, dtype=torch.bool, device=device).tril()
    hide = torch.ones(L, dtype=torch.bool, device=device)
    hide[kidx] = False
    m[L:, :L] &= ~hide
    lg_mask = model(ids, attention_mask=m[None, None], logits_to_keep=s).logits[0]
    rec["evicted_edit_vs_masked_full_forward"] = cmp(lg_ev, lg_mask)
    rec["evicted_fraction_in_check"] = 1 - len(keep) / L
    # (d) the scoring path reproduces the SDPA attention output; (e) INT4 pack round trip
    _, _, diag = KP.question_scores(model, cache0, ids[:, L:], L, validate=True)
    rec["scoring_manual_vs_sdpa_max_rel_err"] = max(diag["manual_vs_sdpa_attn_output_rel_err_per_layer"])
    budget = KB.quant_bytes(L, 4, ch)
    _, info, _ = KP.apply_policy("int4_kivi", cache0, L, ch, budget)
    rec["int4_pack_roundtrip_exact"] = info["pack_roundtrip_exact"]
    rec["int4_packed_bytes_equal_formula"] = info["compressed_bytes"] == budget
    return rec


# ----------------------------------------------------------------------------- C5 codec benchmark
def _time(fn, dev, warmup, reps, after=None):
    for _ in range(warmup):
        fn()
        if after:
            after()
    xs = []
    for _ in range(reps):
        _sync(dev)
        t = time.perf_counter()
        fn()
        _sync(dev)
        xs.append(1000 * (time.perf_counter() - t))
        if after:
            after()
    return {"mean_ms": statistics.mean(xs), "std_ms": statistics.pstdev(xs), "median_ms": statistics.median(xs),
            "min_ms": min(xs), "reps": reps, "warmup": warmup, "unit": "milliseconds", "all_ms": xs}


def _rel_err(x, layout, bits):
    y = KQ.decode(KQ.encode(x, layout, bits), x.dtype)
    return float((y.float() - x.float()).norm() / x.float().norm())


def _group_range(x, layout):
    """Mean over complete 64-element groups of max|x| / median|x| (how much one element dominates a group)."""
    n = (x.shape[2] // KQ.G) * KQ.G
    g = KQ.to_groups(x[:, :, :n].float(), layout).abs().reshape(-1, KQ.G)
    return float((g.max(-1).values / g.median(-1).values.clamp_min(1e-6)).mean())


def _channel_stats(x):
    """x (1, H, L, d) -> per-channel (H*d) max|x| and mean|x| over tokens, and top/median channel ratios."""
    a = x[0].float().abs()                                  # (H, L, d)
    mx = a.amax(1).reshape(-1)
    mn = a.mean(1).reshape(-1)
    return {"max_abs_per_channel": mx.tolist(), "mean_abs_per_channel": mn.tolist(),
            "top_over_median_channel_max_abs": float(mx.max() / mx.median()),
            "top_over_median_channel_mean_abs": float(mn.max() / mn.median()),
            "top_channel": int(mx.argmax())}


@torch.no_grad()
def kv_outlier_stats(cache, bits):
    """DIAGNOSTIC: per layer, per-channel |K| and |V| statistics of an FP16 cache and the INT`bits` relative
    reconstruction error of K and V under token-wise and channel-wise grouping (same codec as the policies)."""
    rows = []
    for i, l in enumerate(cache.layers):
        row = {"layer": i}
        for name, x in (("k", l.keys), ("v", l.values)):
            row[name] = dict(_channel_stats(x),
                             rel_err_tokenwise=_rel_err(x, "tokenwise", bits),
                             rel_err_channelwise=_rel_err(x, "channel", bits),
                             group_max_over_median_tokenwise=_group_range(x, "tokenwise"),
                             group_max_over_median_channelwise=_group_range(x, "channel"))
        rows.append(row)
    return rows


@torch.no_grad()
def codec_bench(model, enc, batch, device):
    n_layers, n_kv, hd = model_dims(model)
    ch = KB.channels(n_layers, n_kv, hd)
    L = enc["n_context"]
    ctx = torch.tensor([enc["ids"][:L]], device=device)
    nxt = torch.tensor([[enc["ids"][L]]], device=device).expand(batch, 1).contiguous()
    # the batch rows are identical copies of one prompt, so prefill once at batch 1 and replicate the cache
    # (a direct batch-8 prefill of the 4096 case runs out of memory on a 16 GB T4; prefill is not timed here)
    one, _ = KP.prefill(model, ctx)
    cache = KP.cache_from_tensors([l.keys.expand(batch, -1, -1, -1).contiguous() for l in one.layers],
                                  [l.values.expand(batch, -1, -1, -1).contiguous() for l in one.layers])
    del one
    _peak_reset(device)
    w, r = C.C_CODEC_WARMUP, C.C_CODEC_REPS
    out = {"case": enc["id"], "batch": batch, "context_len": L, "fp16_cache_bytes": KP.tensor_bytes(cache),
           "fp16_formula_bytes": batch * KB.fp16_bytes(L, ch),
           "prefill": "batch-1 prefill, cache replicated to the batch (not timed)"}
    crop = lambda c=cache: c.crop(L)        # noqa: E731
    _peak_reset(device)
    out["decode_step_fp16"] = _time(lambda: KP.forward_tokens(model, nxt, cache, L), device, w, r, crop)
    out["decode_step_fp16"]["peak_allocated_MiB"] = _peak(device)
    rows = []
    for layout, bits in C.C_CODEC_LAYOUTS:
        kl = "channel" if layout == "kivi" else "tokenwise"
        enc_fn = lambda: [(KQ.encode(l.keys, kl, bits), KQ.encode(l.values, "tokenwise", bits))  # noqa: E731
                          for l in cache.layers]
        packed = enc_fn()
        nbytes = sum(pk.nbytes() + pv.nbytes() for pk, pv in packed)
        rec = {"layout": f"{layout}_int{bits}", "serialized_bytes": nbytes,
               "formula_bytes": batch * KB.quant_bytes(L, bits, ch),
               "packed_tensor_allocated_bytes": sum(sum(t.untyped_storage().nbytes() for t in
                                                        (p.packed, p.scale, p.offset, p.residual))
                                                    for pk, pv in packed for p in (pk, pv))}
        _peak_reset(device)
        rec["pack"] = _time(enc_fn, device, w, r)
        rec["pack"]["peak_allocated_MiB"] = _peak(device)
        dec_fn = lambda: [(KQ.decode(pk), KQ.decode(pv)) for pk, pv in packed]  # noqa: E731
        _peak_reset(device)
        rec["unpack_dequant"] = _time(dec_fn, device, w, r)
        rec["unpack_dequant"]["peak_allocated_MiB"] = _peak(device)

        def step_unpacked():
            kv = dec_fn()
            c2 = KP.cache_from_tensors([k for k, _ in kv], [v for _, v in kv])
            KP.forward_tokens(model, nxt, c2, L)

        _peak_reset(device)
        rec["decode_step_with_unpack"] = _time(step_unpacked, device, w, r)
        rec["decode_step_with_unpack"]["peak_allocated_MiB"] = _peak(device)
        rec["decode_step_slowdown_vs_fp16"] = rec["decode_step_with_unpack"]["mean_ms"] / out["decode_step_fp16"]["mean_ms"]
        rows.append(rec)
        del packed
    out["layouts"] = rows
    del cache
    return out
