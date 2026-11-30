"""Attention operators for Parts A and B. All take (B, H, L, d) tensors.

Part A:  dense_attention (explicit L x L scores), tiled_attention (blockwise online softmax, pure PyTorch,
         backward via autograd), sdpa_attention (torch scaled_dot_product_attention, optionally forced backend).
Part B:  boolean head masks for sliding-window / mixed local+dilated attention (applied through SDPA, i.e. a
         dense mask, NOT a sparse kernel), ELU+1 linear attention in three exact forms (cumsum prefix tensor,
         chunked, recurrent), post-hoc top-k attention, and the B3 local+linear hybrid.

`tiled_attention` is a numerical reference for the FlashAttention *algorithm*; it is not a fused kernel and its
speed says nothing about an IO-aware implementation.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import config as C


# ============================================================================ Part A
def _allowed(Lq, Lk, device, causal=True, key_mask=None, q_offset=None):
    """Boolean (.., Lq, Lk) matrix of permitted pairs. Query i sits at absolute position i + (Lk - Lq)."""
    off = (Lk - Lq) if q_offset is None else q_offset
    qi = torch.arange(Lq, device=device)[:, None] + off
    kj = torch.arange(Lk, device=device)[None, :]
    allowed = kj <= qi if causal else torch.ones(Lq, Lk, dtype=torch.bool, device=device)
    if key_mask is not None:                       # key_mask: (B, Lk) bool, True = key may be attended
        allowed = allowed[None, None] & key_mask[:, None, None, :]
    return allowed


def dense_attention(q, k, v, causal=True, key_mask=None, stable=True):
    """Explicit QK^T, mask, softmax, x V in the input dtype. Rows with no permitted key return 0.
    `stable=False` is the naive exp(s) / sum exp(s) used only to demonstrate overflow."""
    scale = q.shape[-1] ** -0.5
    s = (q @ k.transpose(-1, -2)) * scale
    allowed = _allowed(q.shape[-2], k.shape[-2], q.device, causal, key_mask)
    s = s.masked_fill(~allowed, float("-inf"))
    if stable:
        m = s.detach().amax(-1, keepdim=True)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(s - m)
    else:
        p = torch.exp(s)
    denom = p.sum(-1, keepdim=True)
    p = p / torch.where(denom == 0, torch.ones_like(denom), denom)
    return p @ v


def tiled_attention(q, k, v, tile=C.A_TILE, causal=True, key_mask=None):
    """Exact causal attention, one (query tile, key tile) block at a time, with the online-softmax update
        m' = max(m, max s),  l' = e^{m-m'} l + sum e^{s-m'},  o' = e^{m-m'} o + sum e^{s-m'} V.
    The L x L score matrix is never materialised in the forward pass; running statistics m, l, o are FP32
    (as in FlashAttention), tile matmuls run in the input dtype. Key tiles strictly above the diagonal are
    skipped. Backward is plain autograd, which stores every tile's intermediates (no recomputation)."""
    B, H, L, d = q.shape
    S = k.shape[-2]
    off = S - L
    scale = d ** -0.5
    acc = torch.promote_types(q.dtype, torch.float32)       # FP32 statistics (FP64 if the inputs are FP64)
    outs = []
    for qs in range(0, L, tile):
        qb = q[..., qs:qs + tile, :]
        nq = qb.shape[-2]
        m = torch.full((B, H, nq, 1), float("-inf"), device=q.device, dtype=acc)
        l = torch.zeros((B, H, nq, 1), device=q.device, dtype=acc)
        o = torch.zeros((B, H, nq, d), device=q.device, dtype=acc)
        q_idx = torch.arange(qs, qs + nq, device=q.device)[:, None] + off
        k_end = min(S, qs + nq + off) if causal else S
        for ks in range(0, k_end, tile):
            kt, vt = k[..., ks:ks + tile, :], v[..., ks:ks + tile, :]
            s = (qb @ kt.transpose(-1, -2)).to(acc) * scale
            k_idx = torch.arange(ks, ks + kt.shape[-2], device=q.device)[None, :]
            allowed = (k_idx <= q_idx) if causal else torch.ones_like(k_idx <= q_idx)
            if key_mask is not None:
                allowed = allowed[None, None] & key_mask[:, None, None, ks:ks + kt.shape[-2]]
            if not bool(allowed.all()):
                s = s.masked_fill(~allowed, float("-inf"))
            m_new = torch.maximum(m, s.detach().amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + (p.to(v.dtype) @ vt).to(acc)
            m = m_new
        outs.append((o / torch.where(l == 0, torch.ones_like(l), l)).to(q.dtype))
    return torch.cat(outs, dim=-2)


def tiled_storage_bytes(B, H, L, d, tile, elem_bytes):
    """Forward-pass intermediates of tiled vs dense attention (theoretical, excluding inputs/outputs)."""
    return {"dense_scores_bytes": B * H * L * L * elem_bytes,
            "dense_scores_plus_probs_bytes": 2 * B * H * L * L * elem_bytes,
            "tiled_tile_scores_bytes": B * H * tile * tile * 4,
            "tiled_running_stats_bytes": B * H * tile * (d + 2) * 4}


def _backends():
    from torch.nn.attention import SDPBackend
    return {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}


def sdpa_attention(q, k, v, backend="default", causal=True, attn_mask=None):
    """torch SDPA; `backend` other than 'default' restricts dispatch to that single backend (raises if
    the backend cannot run these inputs on this GPU)."""
    kw = dict(attn_mask=attn_mask, is_causal=causal and attn_mask is None)
    if backend == "default":
        return F.scaled_dot_product_attention(q, k, v, **kw)
    from torch.nn.attention import sdpa_kernel
    with sdpa_kernel(_backends()[backend]):
        return F.scaled_dot_product_attention(q, k, v, **kw)


# ============================================================================ Part B masks
def window_allowed(T, W, device):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (i - j < W)


def dilated_allowed(T, offsets, device):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    off = torch.zeros(max(offsets) + 1, dtype=torch.bool, device=device)
    off[list(offsets)] = True
    delta = i - j
    ok = (delta >= 0) & (delta <= max(offsets))
    return ok & off[delta.clamp(0, max(offsets))]


def head_masks(kind, T, device, n_heads=C.N_HEADS, n_local=None, local_w=None):
    """(H, T, T) boolean masks (True = attend) or None for plain causal attention."""
    if kind == "dense":
        return None
    if kind == "window":
        return window_allowed(T, C.WINDOW, device)[None].expand(n_heads, T, T)
    if kind == "dilated":   # two local heads (preceding 64 positions) + two dilated heads
        loc, dil = window_allowed(T, C.WINDOW, device), dilated_allowed(T, C.DILATED_OFFSETS, device)
        return torch.stack([loc, loc, dil, dil][:n_heads])
    if kind == "hybrid_local":
        return window_allowed(T, local_w, device)[None].expand(n_local, T, T)
    raise ValueError(kind)


def masked_sdpa(q, k, v, mask):
    """Softmax attention restricted by an explicit (H, T, T) boolean mask through SDPA (dense mask)."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(0))


# ============================================================================ Part B linear attention
def elu1(x):
    return F.elu(x) + 1.0


def linear_cumsum(q, k, v, eps=C.LINEAR_EPS):
    """Causal ELU+1 linear attention, parallel form. Materialises the (B, H, T, d, d_v) prefix tensor
    S_t = sum_{s<=t} phi(k_s) v_s^T (reported as such in the resource tables). Computed in FP32."""
    fq, fk, v = elu1(q.float()), elu1(k.float()), v.float()
    S = torch.cumsum(fk.unsqueeze(-1) * v.unsqueeze(-2), dim=2)
    z = torch.cumsum(fk, dim=2)
    num = torch.einsum("bhtd,bhtde->bhte", fq, S)
    den = (fq * z).sum(-1, keepdim=True) + eps
    return num / den


def linear_chunked(q, k, v, eps=C.LINEAR_EPS, chunk=C.LINEAR_CHUNK):
    """Same function as `linear_cumsum`, chunked: exact intra-chunk causal products plus a carried
    (d x d_v) state, so memory grows with chunk^2 rather than T x d x d_v."""
    fq, fk, v = elu1(q.float()), elu1(k.float()), v.float()
    B, H, T, d = fq.shape
    S = torch.zeros(B, H, d, v.shape[-1], device=q.device)
    z = torch.zeros(B, H, d, device=q.device)
    tri = torch.ones(chunk, chunk, device=q.device).tril()
    outs = []
    for s0 in range(0, T, chunk):
        qc, kc, vc = fq[:, :, s0:s0 + chunk], fk[:, :, s0:s0 + chunk], v[:, :, s0:s0 + chunk]
        n = qc.shape[2]
        a = (qc @ kc.transpose(-1, -2)) * tri[:n, :n]
        num = a @ vc + qc @ S
        den = a.sum(-1, keepdim=True) + (qc * z[:, :, None]).sum(-1, keepdim=True) + eps
        outs.append(num / den)
        S = S + kc.transpose(-1, -2) @ vc
        z = z + kc.sum(2)
    return torch.cat(outs, dim=2)


def linear_recurrent(q, k, v, eps=C.LINEAR_EPS):
    """Token-by-token recurrence S_t = S_{t-1} + phi(k_t) v_t^T, z_t = z_{t-1} + phi(k_t) (reference)."""
    fq, fk, v = elu1(q.float()), elu1(k.float()), v.float()
    B, H, T, d = fq.shape
    S = torch.zeros(B, H, d, v.shape[-1], device=q.device)
    z = torch.zeros(B, H, d, device=q.device)
    outs = []
    for t in range(T):
        S = S + fk[:, :, t, :, None] * v[:, :, t, None, :]
        z = z + fk[:, :, t]
        num = torch.einsum("bhd,bhde->bhe", fq[:, :, t], S)
        den = (fq[:, :, t] * z).sum(-1, keepdim=True) + eps
        outs.append(num / den)
    return torch.stack(outs, dim=2)


def linear_state_values(d=C.HEAD_DIM, dv=C.HEAD_DIM):
    """Persistent decoding state of one linear head: S (d x d_v) plus normaliser z (d)."""
    return d * dv + d


# ============================================================================ Part B post-hoc top-k
def topk_attention(q, k, v, k_top):
    """Content-selected attention: every causal score is computed (quadratic), then only the k_top largest
    per query survive the softmax. Used only as a post-hoc diagnostic on trained dense models."""
    T = q.shape[-2]
    s = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
    causal = _allowed(T, T, q.device)
    s = s.masked_fill(~causal, float("-inf"))
    kk = min(k_top, T)
    thresh = s.topk(kk, dim=-1).values[..., -1:]
    s = s.masked_fill(s < thresh, float("-inf"))
    return torch.softmax(s.float(), dim=-1).to(v.dtype) @ v


# ============================================================================ attention module dispatch
_MASK_CACHE = {}


def cached_mask(kind, T, device, **kw):
    key = (kind, T, str(device), tuple(sorted(kw.items())))
    if key not in _MASK_CACHE:
        m = head_masks(kind, T, device, **kw)
        _MASK_CACHE[key] = None if m is None else m.contiguous()
    return _MASK_CACHE[key]


def apply_attention(kind, q, k, v, n_local=None, local_w=None, linear_impl="cumsum"):
    """Dispatch used by the MQAR model. kind: dense | window | dilated | linear | hybrid | topk:<k> | window_test."""
    T = q.shape[-2]
    if kind == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if kind in ("window", "dilated"):
        return masked_sdpa(q, k, v, cached_mask(kind, T, q.device))
    if kind == "linear":
        fn = linear_cumsum if linear_impl == "cumsum" else linear_chunked
        return fn(q, k, v).to(q.dtype)
    if kind == "hybrid":
        loc = masked_sdpa(q[:, :n_local], k[:, :n_local], v[:, :n_local],
                          cached_mask("hybrid_local", T, q.device, n_local=n_local, local_w=local_w))
        fn = linear_cumsum if linear_impl == "cumsum" else linear_chunked
        lin = fn(q[:, n_local:], k[:, n_local:], v[:, n_local:]).to(q.dtype)
        return torch.cat([loc, lin], dim=1)
    if kind.startswith("topk:"):
        return topk_attention(q, k, v, int(kind.split(":")[1]))
    raise ValueError(kind)


def causal_pairs(T):
    return T * (T + 1) // 2


def mask_pairs(mask):
    return int(mask.sum())


def sinusoidal(T, d):
    pos = torch.arange(T, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
