"""Q1 round-to-nearest group-wise PTQ, Q2 AWQ-style activation-aware scaling, Q3 mixed precision.

Quantizer (identical for Q1/Q2/Q3)
  groups: 128 consecutive input columns of one output row;
  s = (w_max - w_min) / (2^b - 1) computed in FP32, then stored (and used) as FP16;
  z = clamp(round(-w_min / s), 0, 2^b - 1)  (integer zero-point, stored with b bits);
  q = clamp(round(w / s) + z, 0, 2^b - 1)   (torch.round = round-half-to-even);
  w_hat = s * (q - z)                       (de-quantized to FP16 for evaluation: fake-quant).
  No clipping search. A ragged last group would be padded by repeating that row's last weight
  (does not change the group's min/max); Qwen2.5-1.5B has d_in in {1536, 8960}, so no padding.

AWQ-style scaling (Q2/Q3), per block, following llm-awq's grouping:
  qkv   : scale s on the input channels of q/k/v; 1/s folded into input_layernorm.weight
  o     : scale on o_proj inputs; 1/s folded into v_proj output rows (+bias). Because of GQA
          (2 KV heads shared by 12 query heads) this is only valid if s is shared by the query
          heads that read the same KV head, so s is built from KV-group-averaged statistics.
  gate/up: 1/s folded into post_attention_layernorm.weight
  down  : 1/s folded into up_proj output rows (valid because down_in = act(gate) * up)
  candidates s = mean|x|^alpha / sqrt(max*min), alpha in a fixed 11-point grid (alpha=0 == RTN);
  search objective = output MSE of the group's *own* linear outputs on calibration inputs,
  computed exactly from the Gram matrix. Every inverse scale is folded, so no extra FP16 scale
  vectors are serialized. Not reproduced from the paper: weight-clipping search, loss on the
  whole attention/MLP module output, and the fused W4A16 inference kernels.
"""
from __future__ import annotations

import math

import torch

from . import config as C
from .layerwise import ref_energy, row_err
from .modeling import get_proj
from .storage import pack_bits, quant_bytes

FP16_TINY = 1e-6


def quantize_groupwise(w, bits, group=C.GROUP_SIZE, return_codes=False):
    w32 = w.float()
    d_out, d_in = w32.shape
    gpr = math.ceil(d_in / group)
    pad = gpr * group - d_in
    if pad:
        w32 = torch.cat([w32, w32[:, -1:].expand(d_out, pad)], 1)
    g = w32.view(d_out, gpr, group)
    wmin, wmax = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((wmax - wmin) / qmax).clamp(min=FP16_TINY).half().float()   # stored FP16 scale
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(g / s) + z, 0, qmax)
    deq = ((q - z) * s).view(d_out, gpr * group)[:, :d_in].to(w.dtype)
    if return_codes:
        return deq, q.to(torch.uint8), s.half().squeeze(-1), z.to(torch.uint8).squeeze(-1)
    return deq


GROUPS = (("qkv", ("q_proj", "k_proj", "v_proj"), "attn_in"),
          ("o", ("o_proj",), "o_in"),
          ("gateup", ("gate_proj", "up_proj"), "mlp_in"),
          ("down", ("down_proj",), "down_in"))


def _scale(mx, alpha):
    s = mx.pow(alpha).clamp(min=1e-4)
    return s / (s.max() * s.min()).sqrt()


def _gqa_stat(mx, cfg):
    """Average o_proj input statistics over the query heads sharing a KV head -> (n_kv*hd,)"""
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_kv, rep = cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads
    return mx.view(n_kv, rep, hd).mean(1).reshape(-1), (n_kv, rep, hd)


def _expand_gqa(s_kv, dims):
    n_kv, rep, hd = dims
    return s_kv.view(n_kv, 1, hd).expand(n_kv, rep, hd).reshape(-1)


def _eff_weight(W, s, bits):
    """Weight seen by the original inputs after folding s and quantizing: deq(Q(W diag s)) diag(1/s)."""
    Ws = (W.float() * s[None, :]).to(W.dtype)          # what is stored in FP16 after folding
    return quantize_groupwise(Ws, bits).float() / s[None, :]


def make_quant_fn(bits_map, alpha_grid=C.AWQ_ALPHA_GRID, fisher=None, quantize=True, model_cfg=None,
                  pack=True):
    """bits_map[(layer, proj)] -> bits. alpha_grid=(0,) gives plain RTN (Q1).
    quantize=False only applies the (function-preserving) scaling: used to verify the folds."""

    def fn(idx, layer, stats, dense_out=None, runner=None, **_):
        info = {"proj": {}, "groups": {}}
        lin = {p: get_proj(layer, p) for p in C.ELIGIBLE}
        W0 = {p: lin[p].weight.data.clone() for p in C.ELIGIBLE}
        chosen = {}
        for gname, projs, site in GROUPS:
            st = stats[site]
            mx = st.mean_abs
            dims = None
            if gname == "o":
                mx, dims = _gqa_stat(mx, model_cfg)
            E = {p: ref_energy(W0[p], st.G) for p in projs}
            losses, best = {}, None
            for a in alpha_grid:
                s = _scale(mx, a)
                s_full = _expand_gqa(s, dims) if gname == "o" else s
                per = {}
                for p in projs:
                    re = row_err(_eff_weight(W0[p], s_full, bits_map[(idx, p)]) - W0[p].float(), st.G)
                    per[p] = re
                loss = sum(v.sum().item() for v in per.values())
                losses[str(a)] = loss
                if best is None or loss < best[0]:
                    best = (loss, a, s, s_full, per)
            _, a, s, s_full, per = best
            chosen[gname] = (s, s_full)
            info["groups"][gname] = {"alpha": a, "loss_by_alpha": losses,
                                     "loss_rtn": losses.get("0.0"), "loss_best": best[0]}
            for p in projs:
                rec = {"bits": bits_map[(idx, p)], "alpha": a, "rel_out_err": (per[p].sum() / E[p]).item()}
                if fisher is not None:
                    rec["fisher_err"] = (per[p] * fisher[(idx, p)].to(per[p].device)).sum().item()
                info["proj"][p] = rec
        _apply_folds(layer, lin, chosen)
        if runner is not None and dense_out is not None:
            # full-precision rescaling must preserve the block's outputs before rounding
            x0 = runner.inps[: runner.chunk]
            o = layer(x0, **runner.kw)
            o = o[0] if isinstance(o, tuple) else o
            ref = dense_out[: runner.chunk].float()
            info["fold_check_max_abs"] = (o.float() - ref).abs().max().item()
            info["fold_check_rel"] = ((o.float() - ref).pow(2).sum() / (ref - x0.float()).pow(2).sum()).item()
        if quantize:
            for p in C.ELIGIBLE:
                b = bits_map[(idx, p)]
                Wf = lin[p].weight.data
                deq, q, sc, z = quantize_groupwise(Wf, b, return_codes=True)
                lin[p].weight.data.copy_(deq)
                nb = quant_bytes(*Wf.shape, b)
                info["proj"][p]["bytes_formula"] = nb["total"]
                if pack:
                    pb = pack_bits(q, b).numel() + sc.numel() * 2 + pack_bits(z, b).numel()
                    info["proj"][p]["bytes_packed"] = pb
                    assert pb == nb["total"], (pb, nb)
        return info
    return fn


@torch.no_grad()
def _apply_folds(layer, lin, chosen):
    def mul_cols(w, s):
        w.data.copy_((w.data.float() * s[None, :]).to(w.dtype))

    def div_rows(w, s):
        w.data.copy_((w.data.float() / s[:, None]).to(w.dtype))

    def div_vec(v, s):
        v.data.copy_((v.data.float() / s).to(v.dtype))

    s, _ = chosen["qkv"]
    div_vec(layer.input_layernorm.weight, s)
    for p in ("q_proj", "k_proj", "v_proj"):
        mul_cols(lin[p].weight, s)
    s_kv, s_full = chosen["o"]
    div_rows(lin["v_proj"].weight, s_kv)
    if lin["v_proj"].bias is not None:
        div_vec(lin["v_proj"].bias, s_kv)
    mul_cols(lin["o_proj"].weight, s_full)
    s, _ = chosen["gateup"]
    div_vec(layer.post_attention_layernorm.weight, s)
    mul_cols(lin["gate_proj"].weight, s)
    mul_cols(lin["up_proj"].weight, s)
    s, _ = chosen["down"]
    div_rows(lin["up_proj"].weight, s)
    mul_cols(lin["down_proj"].weight, s)


# ----------------------------------------------------------------------------- Q3 allocation rule
def allocate_bits(err, cost, budget, options=C.MIXED_BITS):
    """Multiple-choice knapsack:  minimise sum_u err[u][b_u]  s.t.  sum_u cost[u][b_u] <= budget.
    Solved by Lagrangian relaxation (bisection on the byte price mu: each unit independently picks
    argmin err + mu*cost), then a greedy pass spending leftover bytes on the upgrades with the best
    error reduction per byte. Assumes errors add across units (interactions are ignored)."""
    units = list(err)
    e = {u: {b: float(err[u][b]) for b in options} for u in units}
    scale = max(max(v.values()) for v in e.values()) or 1.0
    en = {u: {b: e[u][b] / scale for b in options} for u in units}
    cmin = sum(min(cost[u].values()) for u in units)
    assert cmin <= budget, "budget infeasible even at the lowest width"

    def pick(mu):
        ch = {u: min(options, key=lambda b: (en[u][b] + mu * cost[u][b], cost[u][b])) for u in units}
        return ch, sum(cost[u][ch[u]] for u in units)

    lo, hi = 0.0, 1.0
    while pick(hi)[1] > budget:
        hi *= 4
    if pick(lo)[1] <= budget:
        ch, tot = pick(lo)
    else:
        for _ in range(200):
            mid = (lo + hi) / 2
            if pick(mid)[1] > budget:
                lo = mid
            else:
                hi = mid
        ch, tot = pick(hi)
    while True:   # greedy fill
        best = None
        for u in units:
            for b in options:
                dc = cost[u][b] - cost[u][ch[u]]
                de = en[u][ch[u]] - en[u][b]
                if dc > 0 and de > 0 and tot + dc <= budget:
                    r = de / dc
                    if best is None or r > best[0]:
                        best = (r, u, b, dc)
        if best is None:
            break
        _, u, b, dc = best
        ch[u] = b
        tot += dc
    assert tot <= budget
    return ch, tot, sum(e[u][ch[u]] for u in units)
