"""Measured execution cost: prefill latency, 64-token decode latency, peak allocated GPU memory,
and a probe for sparse kernels. All compressed models here still execute *dense FP16* matmuls
(pruned weights are zeros, quantized weights are de-quantized FP16), which is what is measured."""
from __future__ import annotations

import statistics
import time

import torch

from . import config as C


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _stats(xs):
    return {"mean_ms": statistics.mean(xs), "std_ms": statistics.pstdev(xs), "median_ms": statistics.median(xs),
            "min_ms": min(xs), "reps": len(xs), "all_ms": xs}


@torch.no_grad()
def latency(model, device, token_pool, prefill_lens=C.PREFILL_LENS, decode_tokens=C.DECODE_TOKENS,
            warmup=C.LATENCY_WARMUP, reps=C.LATENCY_REPS):
    """token_pool: a fixed 1-D LongTensor of real text tokens (same for every condition)."""
    res = {"unit": "milliseconds", "batch_size": 1, "warmup": warmup, "reps": reps}
    cuda = torch.device(device).type == "cuda"
    for L in prefill_lens:
        ids = token_pool[:L].to(device)[None]
        assert ids.shape[1] == L, "token pool too short"
        times = []
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for r in range(warmup + reps):
            _sync(device)
            t0 = time.perf_counter()
            model(ids, use_cache=True)
            _sync(device)
            if r >= warmup:
                times.append(1000 * (time.perf_counter() - t0))
        res[f"prefill_{L}"] = _stats(times)
        if cuda:
            res[f"prefill_{L}"]["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
            res[f"prefill_{L}"]["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
    # decode: prefill 512 tokens (not timed), then time `decode_tokens` single-token greedy steps
    ids = token_pool[:512].to(device)[None]
    times = []
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for r in range(warmup + reps):
        out = model(ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        _sync(device)
        if r >= warmup:
            times.append(1000 * (time.perf_counter() - t0))
    res[f"decode_{decode_tokens}"] = _stats(times)
    res[f"decode_{decode_tokens}"]["ms_per_token"] = statistics.mean(times) / decode_tokens
    if cuda:
        res[f"decode_{decode_tokens}"]["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    return res


def weight_memory_MiB(model):
    seen, total = set(), 0
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel() * p.element_size()
    return total / 2**20


def sparse_kernel_probe(device):
    """Check whether PyTorch semi-structured (2:4) sparse kernels run on this GPU. T4 (sm_75) is
    expected to be unsupported; we record the outcome instead of assuming acceleration."""
    if torch.device(device).type != "cuda":
        return {"supported": False, "reason": "no CUDA device"}
    try:
        from torch.sparse import to_sparse_semi_structured
        w = torch.randn(128, 128, device=device, dtype=torch.float16)
        mask = torch.tensor([1, 1, 0, 0], device=device, dtype=torch.bool).repeat(128, 32)
        sw = to_sparse_semi_structured(w * mask)
        _ = torch.nn.functional.linear(torch.randn(64, 128, device=device, dtype=torch.float16), sw)
        return {"supported": True}
    except Exception as e:   # noqa: BLE001
        return {"supported": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"}
