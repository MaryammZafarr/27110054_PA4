"""Serialized KV-cache byte accounting and matched-budget plans (batch size 1).

With ch = 2 * n_layers * H_kv * d_h stored channels (K and V):
    M_b(L) = ch * [floor(L/64) * (64 b / 8 + 4) + 2 (L mod 64)],   M_16(L) = 4 n_layers H_kv d_h L = ch * 2 L.
The budget of every compressed policy is the measured packed size of the uniform INT4 channel-wise-K /
token-wise-V cache of the pre-question context (equal to M_4(L) for this convention).

Position indices: the question-aware ranking is SHARED by all layers and heads, so its retained-position list is
stored once (int16, 2 bytes per position), not per layer/head. Sink+recent needs only two int32 boundaries.
"""
from __future__ import annotations

from . import config as C

G = C.C_GROUP


def channels(n_layers, n_kv, head_dim):
    return 2 * n_layers * n_kv * head_dim


def quant_bytes(L, bits, ch):
    return ch * ((L // G) * (G * bits // 8 + C.C_META_BYTES) + 2 * (L % G))


def fp16_bytes(n, ch):
    return ch * 2 * n


def evict_plan(budget, L, ch, policy):
    """Largest number of FP16 positions n (incl. 8 sink + 64 recent) whose bytes do not exceed the budget."""
    if policy == "evict_sink_recent":
        per, fixed = 0, C.C_SINK_RECENT_INDEX_BYTES
    elif policy == "evict_question":
        per, fixed = C.C_INDEX_BYTES, 0
    else:
        raise ValueError(policy)
    n = min(L, (budget - fixed) // (2 * ch + per))
    assert n >= C.C_SINK + C.C_RECENT, f"budget too small for the safeguards (n={n})"
    total = fp16_bytes(n, ch) + n * per + fixed
    assert total <= budget
    return {"n_kept": int(n), "index_bytes": int(n * per + fixed), "kv_bytes": fp16_bytes(n, ch),
            "total_bytes": int(total), "budget_bytes": int(budget)}


def hybrid_bytes(L, n_sel, ch, low_bits=2):
    n_low = L - n_sel
    g, r = n_low // G, n_low % G
    n_fp16 = n_sel + r                  # selected FP16 positions + incomplete low-precision residual
    kv_fp16 = fp16_bytes(n_fp16, ch)
    low = ch * g * (G * low_bits // 8 + C.C_META_BYTES)
    idx = n_fp16 * C.C_INDEX_BYTES      # one shared int16 list of FP16 positions; low set is the complement
    return {"n_selected_fp16": n_sel, "n_residual_fp16": r, "n_low": g * G, "n_low_groups_per_channel": g,
            "fp16_kv_bytes": kv_fp16, "low_bytes": low, "index_bytes": idx, "total_bytes": kv_fp16 + low + idx}


def hybrid_plan(budget, L, ch, low_bits=2):
    """Largest number of selected FP16 positions such that FP16 payload + INT2 groups + metadata + residual +
    indices fit the budget. Scans every n_sel (bytes are not monotone in n_sel because of the residual)."""
    best = None
    for n_sel in range(C.C_SINK + C.C_RECENT, L + 1):
        b = hybrid_bytes(L, n_sel, ch, low_bits)
        if b["total_bytes"] <= budget:
            best = b
    assert best is not None, "hybrid cannot fit the safeguards in the budget"
    return {**best, "budget_bytes": int(budget), "low_bits": low_bits}
