"""Part B resource accounting: theoretical attended pairs / persistent state at T=256, exact two-layer
reachability of every test query, and the forward-only inference sweep (measured).

Window, dilated and hybrid-local attention are executed with an explicit dense boolean (H, T, T) mask through
SDPA, so their measured time and memory are those of masked dense attention, not of a sparse kernel. Linear
attention is measured in its cumsum form (materialises a T x d x d_v prefix tensor) and its chunked form.
"""
from __future__ import annotations

import gc
import statistics
import time

import numpy as np
import torch

from . import config as C
from .attention import dilated_allowed, linear_state_values, window_allowed
from .mqar_model import Attention, MQARModel, n_params


def _arch_masks(kind, T, n_local=None, local_w=None):
    """Per-head (H, T, T) boolean pair sets as the architecture can access them (dense = causal)."""
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    if kind in ("dense", "linear"):
        return causal[None].expand(C.N_HEADS, T, T)
    if kind == "window":
        return window_allowed(T, C.WINDOW, "cpu")[None].expand(C.N_HEADS, T, T)
    if kind == "dilated":
        loc, dil = window_allowed(T, C.WINDOW, "cpu"), dilated_allowed(T, C.DILATED_OFFSETS, "cpu")
        return torch.stack([loc, loc, dil, dil])
    if kind == "hybrid":
        loc = window_allowed(T, local_w, "cpu")
        return torch.stack([loc] * n_local + [causal] * (C.N_HEADS - n_local))
    raise ValueError(kind)


def theoretical(kind, T=C.T, n_local=None, local_w=None):
    m = _arch_masks(kind, T, n_local, local_w)
    d = C.HEAD_DIM
    softmax_heads = {"dense": C.N_HEADS, "window": C.N_HEADS, "dilated": C.N_HEADS, "linear": 0,
                     "hybrid": n_local}[kind]
    rec = {"kind": kind, "T": T}
    if kind == "linear":
        rec["softmax_pairs_per_layer"] = 0
        rec["note"] = "no softmax pairs: each query reads a d x d_v state (all T earlier tokens summarised)"
    else:
        sm = m[:softmax_heads]
        rec["softmax_pairs_per_layer"] = int(sm.sum())
        rec["softmax_pairs_per_head"] = [int(x) for x in sm.sum((1, 2))]
        rec["mean_candidate_positions_per_query_per_head"] = [float(x) / T for x in sm.sum((1, 2))]
    rec["max_candidate_positions_per_query_per_head"] = [int(x) for x in m.sum(-1).amax(-1)]
    rec["dense_causal_pairs_per_layer"] = C.N_HEADS * T * (T + 1) // 2
    # persistent per-layer decoding state (values) needed to continue generation after T tokens
    if kind == "dense":
        state = 2 * T * C.N_HEADS * d
        what = f"full KV cache of {T} tokens"
    elif kind == "window":
        state = 2 * C.WINDOW * C.N_HEADS * d
        what = f"KV ring buffer of {C.WINDOW} tokens"
    elif kind == "dilated":
        span = max(C.DILATED_OFFSETS) + 1
        state = 2 * C.WINDOW * 2 * d + 2 * span * 2 * d
        what = f"2 local heads x {C.WINDOW} tokens + 2 dilated heads x last {span} tokens (offsets reach 252)"
    elif kind == "linear":
        state = C.N_HEADS * linear_state_values()
        what = "4 heads x (S: 32x32 + z: 32)"
    else:
        state = n_local * 2 * local_w * d + (C.N_HEADS - n_local) * linear_state_values()
        what = f"{n_local} local heads x {local_w}-token KV buffer + {C.N_HEADS - n_local} linear states"
    rec.update(state_values_per_layer=state, state_bytes_per_layer_fp32=4 * state,
               state_bytes_per_layer_fp16=2 * state, state_description=what)
    return rec


def reachability(kind, cells_np, n_local=None, local_w=None, T=C.T):
    """Exact 2-layer information paths: R = (A A) with A = union of head masks plus the residual identity.
    A query can only possibly be answered if its value token (source+1) is reachable."""
    A = _arch_masks(kind, T, n_local, local_w).any(0) | torch.eye(T, dtype=torch.bool)
    Af = A.float()
    R = (Af @ Af) > 0
    one = A
    rows = {}
    for (k, regime), d in cells_np.items():
        q = torch.from_numpy(d["qpos"].reshape(-1).astype(np.int64))
        val = torch.from_numpy(d["src"].reshape(-1).astype(np.int64)) + 1
        rows[f"K{k}/{regime}"] = {"frac_value_reachable_2layers": float(R[q, val].float().mean()),
                                  "frac_value_in_direct_1layer_access": float(one[q, val].float().mean())}
    i = torch.arange(T)
    maxd = int(max((i[R[t]].min() - t).abs() for t in range(T)))
    label = kind if kind != "hybrid" else f"hybrid_l{n_local}w{local_w}"
    return {"kind": label, "max_two_layer_span": maxd, "per_cell": rows}


# ----------------------------------------------------------------------------- forward-only sweep
def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


SWEEP_SPECS = {"dense_sdpa": ("dense", None, None, "cumsum"), "window_mask": ("window", None, None, "cumsum"),
               "dilated_mask": ("dilated", None, None, "cumsum"), "linear_cumsum": ("linear", None, None, "cumsum"),
               "linear_chunked": ("linear", None, None, "chunked"), "b3_hybrid": ("hybrid", 2, 16, "cumsum")}
SWEEP_IMPL = {"dense_sdpa": "SDPA is_causal (no mask tensor)",
              "window_mask": "SDPA with dense bool (H,T,T) mask - not a sparse kernel",
              "dilated_mask": "SDPA with dense bool (H,T,T) mask - not a sparse kernel",
              "linear_cumsum": "cumsum prefix tensor (B,H,T,d,d_v) materialised",
              "linear_chunked": "chunked (64) exact causal linear attention, carried d x d_v state",
              "b3_hybrid": "local heads: SDPA dense bool mask; linear heads: cumsum prefix tensor"}


@torch.no_grad()
def inference_sweep(device, hybrid=(2, 16), log=print):
    from . import attention as A
    rows = []
    for T in C.B_SWEEP_T:
        g = torch.Generator().manual_seed(C.SEED + T)
        x = torch.randn(C.B_SWEEP_B, T, C.D_MODEL, generator=g).to(device)
        for op in C.B_SWEEP_OPS:
            kind, nl, lw, impl = SWEEP_SPECS[op]
            if op == "b3_hybrid":
                nl, lw = hybrid
            torch.manual_seed(C.SEED)
            mod = Attention(kind, n_local=nl, local_w=lw).to(device).eval()
            B, H, d = C.B_SWEEP_B, C.N_HEADS, C.HEAD_DIM

            def run():
                q, k, v = mod.qkv(x).view(B, T, 3, H, d).permute(2, 0, 3, 1, 4)
                y = A.apply_attention(kind, q, k, v, n_local=nl, local_w=lw, linear_impl=impl)
                return mod.out(y.transpose(1, 2).reshape(B, T, C.D_MODEL))

            rec = {"T": T, "op": op, "impl": SWEEP_IMPL[op], "B": B, "H": H, "d": d, "unit": "milliseconds",
                   "warmup": C.A_WARMUP, "reps": C.A_REPS}
            n_mask_heads = {"window_mask": H, "dilated_mask": H, "b3_hybrid": nl}.get(op, 0)
            n_prefix_heads = {"linear_cumsum": H, "b3_hybrid": H - (nl or 0)}.get(op, 0)
            mask_bytes = n_mask_heads * T * T                      # torch.bool = 1 byte per pair
            prefix = B * n_prefix_heads * T * d * d * 4
            rec.update(mask_tensor_bytes=mask_bytes, prefix_tensor_bytes_theoretical=prefix)
            try:
                A._MASK_CACHE.clear()
                for _ in range(C.A_WARMUP):
                    run()
                _sync(device)
                if torch.device(device).type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                xs = []
                for _ in range(C.A_REPS):
                    _sync(device)
                    t = time.perf_counter()
                    run()
                    _sync(device)
                    xs.append(1000 * (time.perf_counter() - t))
                rec.update(status="ok", mean_ms=statistics.mean(xs), std_ms=statistics.pstdev(xs),
                           median_ms=statistics.median(xs), all_ms=xs)
                if torch.device(device).type == "cuda":
                    rec["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
                    rec["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
            except RuntimeError as e:
                rec["status"] = "oom" if "out of memory" in str(e).lower() else f"error: {str(e)[:200]}"
            A._MASK_CACHE.clear()
            gc.collect()
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
            rows.append(rec)
            log(f"  sweep T={T} {op}: {rec['status']}")
    return rows


def param_counts(hybrid_choices=((1, 16), (2, 16))):
    out = {k: n_params(MQARModel(k)) for k in ("dense", "window", "dilated", "linear")}
    for nl, w in hybrid_choices:
        out[f"hybrid_l{nl}w{w}"] = n_params(MQARModel("hybrid", n_local=nl, local_w=w))
    return out
