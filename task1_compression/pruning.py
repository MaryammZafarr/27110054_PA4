"""P1 magnitude pruning, P2 Wanda, 2:4 structured masks, exact zero-count bookkeeping and the
dense-model sensitivity pass used by P3 and the RQ1 analysis."""
from __future__ import annotations

import math

import numpy as np
import torch

from . import config as C
from .layerwise import ref_energy, row_err
from .modeling import get_proj


# ----------------------------------------------------------------------------- scores and masks
def scores(W, method, xnorm=None):
    if method == "magnitude":
        return W.abs().float()                                  # S_ij = |W_ij|
    if method == "wanda":
        return W.abs().float() * xnorm.float()[None, :]         # S_ij = |W_ij| * ||X_j||_2
    raise ValueError(method)


def rowwise_mask(S, k_per_row):
    """True = pruned. Removes the k_r lowest-scoring weights in every output row r
    (ties broken by column index via a stable sort)."""
    d_out, d_in = S.shape
    k = torch.as_tensor(k_per_row, device=S.device).reshape(-1)
    if k.numel() == 1:
        k = k.expand(d_out)
    order = torch.argsort(S, dim=1, stable=True)
    prune_pos = torch.arange(d_in, device=S.device)[None, :] < k[:, None]
    mask = torch.zeros_like(S, dtype=torch.bool)
    mask.scatter_(1, order, prune_pos)
    return mask


def nm_mask(S, n=2, m=4):
    """n:m mask along input channels: keep the n highest scores in each group of m contiguous inputs."""
    d_out, d_in = S.shape
    assert d_in % m == 0
    g = S.reshape(d_out, d_in // m, m)
    order = torch.argsort(g, dim=-1, stable=True)
    prune = torch.zeros_like(g, dtype=torch.bool)
    prune.scatter_(-1, order[..., : m - n], True)
    return prune.reshape(d_out, d_in)


def k_vector(d_out, zeros):
    """Spread an exact number of zeros over rows: every row gets floor(z/d_out), the first
    (z mod d_out) rows one more (integer-weight rounding, deterministic)."""
    base, extra = divmod(int(zeros), d_out)
    k = torch.full((d_out,), base, dtype=torch.long)
    k[:extra] += 1
    return k


def uniform_zero_counts(shapes, s):
    """Uniform target: every row of every projection prunes round(s*d_in) weights."""
    return {key: d_out * int(round(s * d_in)) for key, (d_out, d_in) in shapes.items()}


def exact_zero_counts(shapes, block_sparsity, target_total):
    """Turn per-block sparsities into integer zero counts per projection whose sum is exactly
    `target_total` (largest-remainder rounding)."""
    raw = {key: block_sparsity[key[0]] * d_out * d_in for key, (d_out, d_in) in shapes.items()}
    z = {key: int(math.floor(v)) for key, v in raw.items()}
    rem = int(target_total - sum(z.values()))
    order = sorted(raw, key=lambda k: (raw[k] - z[k]), reverse=True)
    if rem >= 0:
        for key in order[:rem]:
            z[key] += 1
    else:
        for key in order[::-1][: -rem]:
            z[key] -= 1
    assert sum(z.values()) == target_total
    return z


# ----------------------------------------------------------------------------- layer functions
def make_prune_fn(method, zero_counts=None, structure="unstructured", fisher=None, store=None):
    """Build a LayerwiseRunner callback. zero_counts[(layer, proj)] = exact number of zeros."""
    store = store if store is not None else {}

    def fn(idx, layer, stats, **_):
        info = {"proj": {}}
        for p in C.ELIGIBLE:
            lin = get_proj(layer, p)
            W = lin.weight.data
            st = stats[C.SITE[p]]
            S = scores(W, method, st.norm)
            if structure == "2:4":
                mask = nm_mask(S, 2, 4)
            else:
                mask = rowwise_mask(S, k_vector(W.shape[0], zero_counts[(idx, p)]).to(W.device))
            rec = {"zeros_masked": int(mask.sum())}
            if st.G is not None:
                dW = torch.where(mask, -W.float(), torch.zeros((), device=W.device))
                re = row_err(dW, st.G)
                rec["rel_out_err"] = (re.sum() / ref_energy(W, st.G)).item()
                if fisher is not None:
                    rec["fisher_err"] = (re * fisher[(idx, p)].to(re.device)).sum().item()
            W.masked_fill_(mask, 0)
            rec["nonzeros_after"] = int((W != 0).sum())
            info["proj"][p] = rec
        return info
    return fn


# ----------------------------------------------------------------------------- dense sensitivity pass
def _quantiles(x, qs=(0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1.0)):
    x = x.reshape(-1).float()
    if x.numel() > 2_000_000:   # torch.quantile has an input-size limit; use a fixed-seed subsample
        g = torch.Generator(device="cpu").manual_seed(C.SEED)
        idx = torch.randint(0, x.numel(), (2_000_000,), generator=g).to(x.device)
        x = x[idx]
    return dict(zip([str(q) for q in qs], torch.quantile(x, torch.tensor(qs, device=x.device)).tolist()))


def _spearman(a, b, n=200_000):
    g = torch.Generator(device="cpu").manual_seed(C.SEED)
    idx = torch.randint(0, a.numel(), (min(n, a.numel()),), generator=g).to(a.device)
    x, y = a.reshape(-1)[idx].float(), b.reshape(-1)[idx].float()
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx @ ry / (rx.norm() * ry.norm() + 1e-12)).item()


def make_dense_analysis_fn(fisher, store):
    """Runs on the *unchanged* model (propagate='dense'). For every projection and every target
    sparsity it computes the magnitude and Wanda masks *in isolation* and records:
    relative and Fisher-weighted output error, mask overlap, score distributions, activation-norm
    outlier statistics and OWL outlier ratios. Weights are not modified. Activation statistics
    (norms, mean|x|) are stored so later probes can reuse them."""

    def fn(idx, layer, stats, **_):
        info = {"proj": {}}
        block_scores = []
        for site, st in stats.items():
            store.setdefault("act_norm", {})[(idx, site)] = st.norm.cpu()
            store.setdefault("act_meanabs", {})[(idx, site)] = st.mean_abs.cpu()
        for p in C.ELIGIBLE:
            W = get_proj(layer, p).weight.data
            st = stats[C.SITE[p]]
            Smag, Swan = scores(W, "magnitude"), scores(W, "wanda", st.norm)
            block_scores.append(Swan.reshape(-1))
            E = ref_energy(W, st.G)
            F = fisher[(idx, p)].to(W.device)
            rec = {"shape": list(W.shape), "ref_energy": E.item(),
                   "weight_abs_q": _quantiles(Smag), "wanda_score_q": _quantiles(Swan),
                   "spearman_abs_vs_wanda": _spearman(Smag, Swan),
                   "act_norm_max_over_median": (st.norm.max() / st.norm.median()).item(),
                   "act_norm_top1pct_share": (st.sq.sort(descending=True).values[: max(1, st.sq.numel() // 100)].sum()
                                              / st.sq.sum()).item(),
                   "per_sparsity": {}}
            om, ow = torch.argsort(Smag, dim=1, stable=True), torch.argsort(Swan, dim=1, stable=True)
            ar = torch.arange(W.shape[1], device=W.device)[None, :]
            for s in C.SPARSITIES:
                k = int(round(s * W.shape[1]))
                pm = torch.zeros_like(W, dtype=torch.bool).scatter_(1, om, (ar < k).expand_as(W))
                pw = torch.zeros_like(W, dtype=torch.bool).scatter_(1, ow, (ar < k).expand_as(W))
                inter = (pm & pw).sum().item()
                d = {"jaccard_mag_wanda": inter / max((pm | pw).sum().item(), 1)}
                for name, m in (("magnitude", pm), ("wanda", pw)):
                    dW = torch.where(m, -W.float(), torch.zeros((), device=W.device))
                    re = row_err(dW, st.G)
                    d[f"{name}_rel_out_err"] = (re.sum() / E).item()
                    d[f"{name}_fisher_err"] = (re * F).sum().item()
                    d[f"{name}_removed_abs_mass"] = (W.abs().float() * m).sum().item() / W.abs().float().sum().item()
                rec["per_sparsity"][str(s)] = d
            info["proj"][p] = rec
        allscores = torch.cat(block_scores)
        mean = allscores.mean()
        info["owl_outlier_ratio"] = {str(M): (allscores > M * mean).float().mean().item() for M in C.OWL_M_REPORT}
        return info
    return fn


# ----------------------------------------------------------------------------- P3 allocation rule
def allocate_sparsity(sens, target, lam, smin=C.P3_SMIN, smax=C.P3_SMAX, use_log=True, weights=None):
    """Higher sensitivity -> lower sparsity.
      z_l = min-max normalised (log) sensitivity in [0, 1]
      s_l = target + lam * (1 - 2 z_l)          (most sensitive block: target - lam)
    then clip to [smin, smax] and shift by a common delta (bisection) so that the parameter-
    weighted mean sparsity equals `target` exactly before integer rounding."""
    u = np.asarray(sens, dtype=np.float64)
    if use_log:
        u = np.log(np.maximum(u, 1e-30))
    span = u.max() - u.min()
    z = (u - u.min()) / span if span > 0 else np.zeros_like(u)
    s = target + lam * (1.0 - 2.0 * z)
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64)
    lo, hi = -1.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if (np.clip(s + mid, smin, smax) * w).sum() / w.sum() < target:
            lo = mid
        else:
            hi = mid
    out = np.clip(s + (lo + hi) / 2, smin, smax)
    assert abs((out * w).sum() / w.sum() - target) < 1e-6
    return out.tolist()
