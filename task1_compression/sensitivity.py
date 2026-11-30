"""Gradient (empirical-Fisher) statistics and isolated block-removal probes.

Fisher-weighted output error: with g = dL/dy the gradient of the calibration loss w.r.t. a
projection output y = W x, a second-order Taylor/empirical-Fisher approximation of the loss
increase caused by a weight change dW is
    dL ~ 1/2 * sum_i F_i * [dW G dW^T]_ii ,  F_i = mean_t g_{t,i}^2 ,  G = sum_t x_t x_t^T
(per-output-channel diagonal Fisher, ignoring cross-channel/cross-token terms).
This combines the activation-aware reconstruction error (Wanda/AWQ/GPTQ) with gradient
sensitivity (Molchanov et al. 2019; HAWQ-V2) and is computed once on the dense model."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from . import config as C
from .evaluation import sequence_nll
from .modeling import eligible_linears


def fisher_output_diag(model, ids, device):
    """Accumulate mean squared output gradients for every eligible projection over the
    calibration set (summed token NLL per sequence, batch 1, parameters frozen)."""
    acc = {(e.layer, e.proj): torch.zeros(e.module.out_features, device=device, dtype=torch.float32)
           for e in eligible_linears(model)}
    hooks = []

    def fwd_hook(key):
        def h(mod, inp, out):
            if out.requires_grad:
                def grad_hook(g):
                    acc[key].add_(g.float().pow(2).sum((0, 1)))   # returns None: gradient unchanged
                out.register_hook(grad_hook)
        return h

    for e in eligible_linears(model):
        hooks.append(e.module.register_forward_hook(fwd_hook((e.layer, e.proj))))
    model.enable_input_require_grads()
    n_tok, skipped, t0 = 0, 0, time.perf_counter()
    try:
        for i in range(ids.shape[0]):
            x = ids[i:i + 1].to(device)
            snapshot = {k: v.clone() for k, v in acc.items()}   # small; lets us drop a non-finite sequence
            logits = model(x, use_cache=False).logits
            loss = F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum")
            loss.backward()
            finite = all(bool(torch.isfinite(v).all()) for v in acc.values())
            if not finite:
                acc.update(snapshot)
                skipped += 1
                continue
            n_tok += x.shape[1] - 1
    finally:
        for h in hooks:
            h.remove()
        model.disable_input_require_grads()
    out = {k: (v / max(n_tok, 1)).cpu() for k, v in acc.items()}
    meta = {"tokens": n_tok, "sequences_skipped_nonfinite": skipped, "time_s": time.perf_counter() - t0,
            "loss": "summed next-token NLL per 512-token sequence"}
    assert all(torch.isfinite(v).all() for v in out.values()), "non-finite Fisher statistics"
    return out, meta


@torch.no_grad()
def block_dnll_probe(model, snapshot, ids, device, norms, sparsities, base_nll=None):
    """Isolated block removal: Wanda-prune ONE block at sparsity s (dense activation norms), measure
    the calibration NLL increase, restore that block. Interactions between blocks are NOT
    measured by this probe (a stated limitation)."""
    from .pruning import k_vector, rowwise_mask, scores
    from .modeling import get_proj
    base = base_nll if base_nll is not None else sequence_nll(model, ids, device)["mean_nll"]
    res = {"base_nll": base, "dnll": {}}
    t0 = time.perf_counter()
    for s in sparsities:
        vals = []
        for l, layer in enumerate(model.model.layers):
            for p in C.ELIGIBLE:
                W = get_proj(layer, p).weight.data
                S = scores(W, "wanda", norms[(l, C.SITE[p])].to(W.device))
                k = k_vector(W.shape[0], W.shape[0] * int(round(s * W.shape[1]))).to(W.device)
                W.masked_fill_(rowwise_mask(S, k), 0)
            nll = sequence_nll(model, ids, device)["mean_nll"]
            vals.append(nll - base)
            snapshot.restore(model, layers={l})
        res["dnll"][str(s)] = vals
    res["time_s"] = time.perf_counter() - t0
    assert all(math.isfinite(v) for vs in res["dnll"].values() for v in vs)
    return res
