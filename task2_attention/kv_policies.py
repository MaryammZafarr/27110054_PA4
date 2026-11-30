"""KV-cache editing for a Hugging Face Qwen2 model (transformers 4.57.1, SDPA attention).

* `forward_tokens` appends tokens to an (edited) DynamicCache while passing the *logical* rotary positions
  explicitly (`position_ids`) and the *physical* cache slots (`cache_position`, a 2-D all-ones mask of the
  physical length). Retained keys already carry their original RoPE rotation, so evicting entries never
  re-rotates anything.
* `question_scores` is a simplified, SnapKV-inspired importance estimate. The question suffix is run once on the
  full FP16 context cache with the ordinary SDPA model. Hooks capture every layer's query projection; queries
  get RoPE at their true positions and FP32 masked softmax attention is computed against the cached
  (already-rotated) keys. Probabilities on the context keys are averaged over suffix queries, all query heads
  and all layers, then average-pooled (width 7). The result is ONE ranking shared by all layers and heads (a
  deliberate simplification: SnapKV selects per layer and head). The suffix entries are then cropped away.
* `apply_policy` builds the compressed working cache and reports measured byte totals.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from . import config as C
from . import kv_budget as KB
from . import kv_quant as KQ


def clone_cache(cache):
    return copy.deepcopy(cache)


def cache_from_tensors(keys, values):
    c = DynamicCache()
    for i, (k, v) in enumerate(zip(keys, values)):
        c.update(k, v, i)
    return c


def cache_len(cache):
    return cache.layers[0].keys.shape[-2]


def tensor_bytes(cache):
    return sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
               for l in cache.layers)


def forward_tokens(model, ids, cache, logical_start, logits_to_keep=1):
    """Append ids (B, s) to `cache`. Returns logits (B, logits_to_keep, V) (0 = all positions)."""
    B, s = ids.shape
    phys = cache_len(cache) if cache is not None and len(cache.layers) else 0
    dev = ids.device
    pos = torch.arange(logical_start, logical_start + s, device=dev)[None].expand(B, s)
    cpos = torch.arange(phys, phys + s, device=dev)
    mask = torch.ones(B, phys + s, dtype=torch.long, device=dev)
    out = model(input_ids=ids, past_key_values=cache, position_ids=pos, cache_position=cpos,
                attention_mask=mask, use_cache=True, logits_to_keep=logits_to_keep)
    return out.logits


def prefill(model, ids):
    cache = DynamicCache()
    logits = forward_tokens(model, ids, cache, 0)
    return cache, logits


# ----------------------------------------------------------------------------- question-aware scores
@torch.no_grad()
def question_scores(model, ctx_cache, suffix_ids, L_ctx, validate=False):
    """Returns (pooled scores (L_ctx,) FP32, raw scores, diagnostics). Never sees the answer or evidence."""
    cfg = model.config
    n_heads, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    cache = clone_cache(ctx_cache)
    caps, attn_out, hooks = {}, {}, []
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_hook(
            lambda m, a, o, i=i: caps.__setitem__(i, o.detach())))
        if validate:
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(
                lambda m, a, i=i: attn_out.__setitem__(i, a[0].detach())))
    try:
        forward_tokens(model, suffix_ids, cache, L_ctx)
    finally:
        for h in hooks:
            h.remove()
    s = suffix_ids.shape[1]
    pos = torch.arange(L_ctx, L_ctx + s, device=suffix_ids.device)[None]
    cos, sin = model.model.rotary_emb(caps[0], pos)
    Lk = L_ctx + s
    qi = torch.arange(s, device=suffix_ids.device)[:, None]
    kj = torch.arange(Lk, device=suffix_ids.device)[None, :]
    allowed = (kj < L_ctx) | (kj - L_ctx <= qi)
    total = torch.zeros(L_ctx, device=suffix_ids.device, dtype=torch.float32)
    val_err = []
    for i, layer in enumerate(model.model.layers):
        q = caps[i].view(1, s, n_heads, hd).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k = repeat_kv(cache.layers[i].keys, n_heads // n_kv).float()
        att = (q.float() @ k.transpose(-1, -2)) * layer.self_attn.scaling
        p = torch.softmax(att.masked_fill(~allowed, float("-inf")), dim=-1)
        total += p[..., :L_ctx].mean(dim=(0, 1, 2))
        if validate:
            v = repeat_kv(cache.layers[i].values, n_heads // n_kv).float()
            ref = attn_out[i].float().view(1, s, n_heads, hd).transpose(1, 2)
            mine = p @ v
            val_err.append(float((mine - ref).norm() / ref.norm()))
    raw = total / len(model.model.layers)
    pooled = F.avg_pool1d(raw[None, None], C.C_POOL, stride=1, padding=C.C_POOL // 2,
                          count_include_pad=False)[0, 0]
    diag = {"suffix_len": s}
    if validate:
        diag["manual_vs_sdpa_attn_output_rel_err_per_layer"] = val_err
    return pooled, raw, diag


def _safeguards(L):
    return set(range(C.C_SINK)) | set(range(L - C.C_RECENT, L))


def question_selection(scores, L, n):
    """Sinks + recents + the (n - 72) highest pooled scores among the rest (ties -> earlier position)."""
    keep = _safeguards(L)
    rest = torch.ones(L, dtype=torch.bool)
    rest[list(keep)] = False
    cand = torch.nonzero(rest).flatten()
    order = torch.argsort(-scores.detach().cpu()[cand].double(), stable=True)
    extra = cand[order[: max(0, n - len(keep))]].tolist()
    return sorted(keep | set(extra))


def sink_recent_selection(L, n):
    return sorted(set(range(C.C_SINK)) | set(range(L - (n - C.C_SINK), L)))


# ----------------------------------------------------------------------------- policies
@torch.no_grad()
def apply_policy(policy, ctx_cache, L, ch, budget, scores=None):
    """Compressed working cache for the pre-question context + measured byte record.
    Returns (cache, info, stream) where `stream` is a QuantStream for the INT4 layouts (else None)."""
    info = {"policy": policy, "budget_bytes": int(budget), "fp16_full_bytes": KB.fp16_bytes(L, ch)}
    dev = ctx_cache.layers[0].keys.device
    if policy == "fp16_full":
        cache = clone_cache(ctx_cache)
        info.update(kept=list(range(L)), compressed_bytes=tensor_bytes(cache), index_bytes=0, physical_len=L)
        return cache, info, None
    if policy in ("evict_sink_recent", "evict_question"):
        plan = KB.evict_plan(budget, L, ch, policy)
        n = plan["n_kept"]
        kept = sink_recent_selection(L, n) if policy == "evict_sink_recent" else question_selection(scores, L, n)
        assert len(kept) == n
        idx = torch.tensor(kept, device=dev)
        cache = cache_from_tensors([l.keys.index_select(2, idx) for l in ctx_cache.layers],
                                   [l.values.index_select(2, idx) for l in ctx_cache.layers])
        measured = tensor_bytes(cache) + plan["index_bytes"]
        assert measured == plan["total_bytes"] <= budget
        info.update(plan=plan, kept=kept, compressed_bytes=measured, index_bytes=plan["index_bytes"], physical_len=n)
        return cache, info, None
    if policy in ("int4_tokenwise", "int4_kivi"):
        kl, vl, bits = KQ.LAYOUTS[policy]
        keys, vals, packed_bytes, group_bytes, exact = [], [], 0, 0, True
        err_k, err_v = [], []
        for l in ctx_cache.layers:
            pk, pv = KQ.encode(l.keys, kl, bits), KQ.encode(l.values, vl, bits)
            wk, wv = KQ.fake_quant(l.keys, kl, bits), KQ.fake_quant(l.values, vl, bits)
            exact &= bool(torch.equal(KQ.decode(pk), wk) and torch.equal(KQ.decode(pv), wv))
            packed_bytes += pk.nbytes() + pv.nbytes()
            group_bytes += (pk.nbytes() - 2 * pk.residual.numel()) + (pv.nbytes() - 2 * pv.residual.numel())
            err_k.append(float((wk.float() - l.keys.float()).norm() / l.keys.float().norm()))
            err_v.append(float((wv.float() - l.values.float()).norm() / l.values.float().norm()))
            keys.append(wk)
            vals.append(wv)
        cache = cache_from_tensors(keys, vals)
        assert packed_bytes == KB.quant_bytes(L, bits, ch), (packed_bytes, KB.quant_bytes(L, bits, ch))
        assert packed_bytes <= budget
        info.update(compressed_bytes=packed_bytes, index_bytes=0, physical_len=L, pack_roundtrip_exact=exact,
                    recon_rel_err_k=sum(err_k) / len(err_k), recon_rel_err_v=sum(err_v) / len(err_v),
                    recon_rel_err_k_per_layer=err_k, recon_rel_err_v_per_layer=err_v,
                    n_quantized_tokens=(L // KQ.G) * KQ.G, kept=list(range(L)))
        stream = KQ.QuantStream(kl, vl, bits, (L // KQ.G) * KQ.G, group_bytes)
        return cache, info, stream
    if policy == "hybrid_int2":
        plan = KB.hybrid_plan(budget, L, ch, low_bits=2)
        sel = question_selection(scores, L, plan["n_selected_fp16"])
        sel_set = set(sel)
        low = [p for p in range(L) if p not in sel_set]
        n_low_q = plan["n_low"]
        low_q, residual = low[:n_low_q], low[n_low_q:]
        assert len(residual) == plan["n_residual_fp16"]
        lq = torch.tensor(low_q, device=dev, dtype=torch.long)
        keys, vals, low_bytes, exact, err_k, err_v = [], [], 0, True, [], []
        for l in ctx_cache.layers:
            k, v = l.keys.clone(), l.values.clone()
            if n_low_q:
                sk, sv = l.keys.index_select(2, lq), l.values.index_select(2, lq)
                pk, pv = KQ.encode(sk, "channel", 2), KQ.encode(sv, "tokenwise", 2)
                wk, wv = KQ.fake_quant(sk, "channel", 2), KQ.fake_quant(sv, "tokenwise", 2)
                exact &= bool(torch.equal(KQ.decode(pk), wk) and torch.equal(KQ.decode(pv), wv))
                low_bytes += pk.nbytes() + pv.nbytes()
                k[:, :, lq], v[:, :, lq] = wk, wv
            err_k.append(float((k.float() - l.keys.float()).norm() / l.keys.float().norm()))
            err_v.append(float((v.float() - l.values.float()).norm() / l.values.float().norm()))
            keys.append(k)
            vals.append(v)
        cache = cache_from_tensors(keys, vals)
        fp16_positions = len(sel) + len(residual)
        measured = low_bytes + KB.fp16_bytes(fp16_positions, ch) + fp16_positions * C.C_INDEX_BYTES
        assert measured == plan["total_bytes"] <= budget, (measured, plan)
        info.update(plan=plan, selected_fp16=sel, residual_fp16=residual, compressed_bytes=measured,
                    index_bytes=fp16_positions * C.C_INDEX_BYTES, physical_len=L, pack_roundtrip_exact=exact,
                    recon_rel_err_k=sum(err_k) / len(err_k), recon_rel_err_v=sum(err_v) / len(err_v),
                    kept=list(range(L)))
        return cache, info, None
    raise ValueError(policy)
