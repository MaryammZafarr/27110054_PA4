"""Part A: correctness of dense / tiled / SDPA attention against a dense FP32 reference, and the benchmark.

The FP32 reference is the explicit dense formula evaluated in blocks of query rows (rows are independent, and
dK/dV are summed over blocks). It is the same mathematics as `dense_attention`, but feasible at every length.
The dense implementation under test is always the unblocked one, so its OOM behaviour is measured, not avoided.
"""
from __future__ import annotations

import gc
import statistics
import time

import torch

from . import config as C
from .attention import dense_attention, sdpa_attention, tiled_attention, tiled_storage_bytes

DT = {"float32": torch.float32, "float16": torch.float16, "float64": torch.float64}


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def _free(dev):
    gc.collect()
    if torch.device(dev).type == "cuda":
        torch.cuda.empty_cache()


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def make_inputs(L, dtype, device, seed=C.SEED):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    shape = (C.A_B, C.A_H, L, C.A_DH)
    q, k, v, do = (torch.randn(shape, generator=g) for _ in range(4))
    return [t.to(device=device, dtype=DT[dtype]) for t in (q, k, v, do)]


def impl_fn(name, tile=None):
    if name == "dense":
        return dense_attention
    if name == "tiled":
        return lambda q, k, v: tiled_attention(q, k, v, tile=tile or C.A_TILE)
    if name.startswith("sdpa_"):
        b = name[5:]
        return lambda q, k, v: sdpa_attention(q, k, v, backend=b)
    raise ValueError(name)


def run_fwd_bwd(fn, q, k, v, do):
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    o = fn(q, k, v)
    o.backward(do)
    return o.detach(), q.grad, k.grad, v.grad


def reference(q, k, v, do, dtype=torch.float32, block=1024):
    """Row-blocked dense causal attention in `dtype`: output and (dQ, dK, dV)."""
    q, k, v, do = (t.to(dtype) for t in (q, k, v, do))
    L = q.shape[-2]
    kk, vv = k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True)
    outs, dqs = [], []
    for s in range(0, L, block):
        e = min(L, s + block)
        qb = q[..., s:e, :].detach().clone().requires_grad_(True)
        kb, vb = kk[..., :e, :], vv[..., :e, :]
        scale = q.shape[-1] ** -0.5
        sc = (qb @ kb.transpose(-1, -2)) * scale
        allowed = torch.arange(e, device=q.device)[None, :] <= torch.arange(s, e, device=q.device)[:, None]
        p = torch.softmax(sc.masked_fill(~allowed, float("-inf")), dim=-1)
        ob = p @ vb
        ob.backward(do[..., s:e, :])
        outs.append(ob.detach())
        dqs.append(qb.grad)
    return torch.cat(outs, -2), torch.cat(dqs, -2), kk.grad, vv.grad


def errors(test, ref):
    out = {}
    for name, a, b in zip(("out", "dq", "dk", "dv"), test, ref):
        if a is None:
            continue
        a, b = a.double(), b.double()
        out[f"{name}_max_abs_err"] = float((a - b).abs().max())
        out[f"{name}_rel_fro_err"] = float((a - b).norm() / b.norm().clamp_min(1e-30))
        out[f"{name}_finite"] = bool(torch.isfinite(a).all())
    return out


# ============================================================================ a_check
def correctness(device, log=print):
    rows = []
    for L in C.A_LENGTHS:
        for dtype in C.A_DTYPES:
            q, k, v, do = make_inputs(L, dtype, device)
            try:
                ref = reference(q, k, v, do, torch.float32)
            except RuntimeError as e:
                rows.append({"L": L, "dtype": dtype, "impl": "reference_fp32", "status": "oom" if is_oom(e) else
                             f"error: {str(e)[:200]}"})
                _free(device)
                continue
            if L <= C.A_FP64_MAX_L:
                r64 = reference(q, k, v, do, torch.float64)
                rows.append({"L": L, "dtype": dtype, "impl": "reference_fp32_vs_fp64", "status": "ok",
                             **errors(ref, r64)})
                del r64
            for impl in ("dense", "tiled", "sdpa_default"):
                try:
                    res = run_fwd_bwd(impl_fn(impl), q, k, v, do)
                    rows.append({"L": L, "dtype": dtype, "impl": impl, "status": "ok", **errors(res, ref)})
                    del res
                except RuntimeError as e:
                    rows.append({"L": L, "dtype": dtype, "impl": impl,
                                 "status": "oom" if is_oom(e) else f"error: {str(e)[:200]}"})
                _free(device)
            del ref
            _free(device)
            log(f"  correctness L={L} {dtype} done")
    return rows


def tile_sweep(device):
    rows = []
    for L in C.A_TILE_SWEEP_LENGTHS:
        for dtype in C.A_DTYPES:
            q, k, v, do = make_inputs(L, dtype, device)
            ref = reference(q, k, v, do, torch.float32)
            for tile in C.A_TILE_SWEEP:
                fn = impl_fn("tiled", tile)
                if L <= 1024:
                    res = run_fwd_bwd(fn, q, k, v, do)
                else:
                    with torch.no_grad():
                        res = (fn(q, k, v), None, None, None)
                rows.append({"L": L, "dtype": dtype, "tile": tile, "backward_checked": L <= 1024, **errors(res, ref)})
            _free(device)
    return rows


def causality(device):
    L, i0 = C.A_CAUSAL_PROBE
    out = []
    for dtype in C.A_DTYPES:
        q, k, v, _ = make_inputs(L, dtype, device)
        g = torch.Generator(device="cpu").manual_seed(C.SEED + 1)
        k2, v2 = k.clone(), v.clone()
        k2[..., i0 + 1:, :] += torch.randn(k2[..., i0 + 1:, :].shape, generator=g).to(k2) * 5
        v2[..., i0 + 1:, :] += torch.randn(v2[..., i0 + 1:, :].shape, generator=g).to(v2) * 5
        for impl in ("dense", "tiled", "sdpa_default"):
            fn = impl_fn(impl)
            with torch.no_grad():
                a, b = fn(q, k, v), fn(q, k2, v2)
            out.append({"dtype": dtype, "impl": impl, "L": L, "perturbed_from": i0 + 1,
                        "max_abs_change_at_or_before_i0": float((a[..., :i0 + 1, :] - b[..., :i0 + 1, :]).abs().max()),
                        "max_abs_change_after_i0": float((a[..., i0 + 1:, :] - b[..., i0 + 1:, :]).abs().max())})
    return out


def edge_cases(device):
    out = {"all_masked_rows": [], "extreme_scores": []}
    L, n_masked = 256, 16
    for dtype in C.A_DTYPES:
        q, k, v, do = make_inputs(L, dtype, device)
        key_mask = torch.ones(C.A_B, L, dtype=torch.bool, device=device)
        key_mask[:, :n_masked] = False     # with causality, query rows 0..15 have no permitted key
        for impl in ("dense", "tiled"):
            fn = (lambda a, b, c: dense_attention(a, b, c, key_mask=key_mask)) if impl == "dense" else \
                (lambda a, b, c: tiled_attention(a, b, c, tile=64, key_mask=key_mask))
            o, dq, dk, dv = run_fwd_bwd(fn, q, k, v, do)
            out["all_masked_rows"].append({
                "dtype": dtype, "impl": impl, "convention": "fully masked row -> output 0, gradient 0",
                "masked_rows_output_max_abs": float(o[..., :n_masked, :].abs().max()),
                "outputs_finite": bool(torch.isfinite(o).all()),
                "grads_finite": bool(all(torch.isfinite(t).all() for t in (dq, dk, dv)))})
        causal = torch.ones(L, L, dtype=torch.bool, device=device).tril()
        mask = causal[None, None] & key_mask[:, None, None, :]
        for backend in ("default", "math", "efficient"):
            try:
                o, dq, dk, dv = run_fwd_bwd(lambda a, b, c: sdpa_attention(a, b, c, backend, causal=False,
                                                                           attn_mask=mask), q, k, v, do)
                rec = {"masked_rows_output_nan": bool(torch.isnan(o[..., :n_masked, :]).any()),
                       "masked_rows_output_max_abs": float(torch.nan_to_num(o[..., :n_masked, :]).abs().max()),
                       "grads_finite": bool(all(torch.isfinite(t).all() for t in (dq, dk, dv))), "status": "ok"}
            except RuntimeError as e:
                rec = {"status": f"unsupported: {str(e)[:200]}"}
            out["all_masked_rows"].append({"dtype": dtype, "impl": f"sdpa_{backend}", **rec,
                                           "convention": "SDPA behaviour recorded as-is"})
    L = 512
    for dtype in C.A_DTYPES:
        for mult in (10.0, 100.0, 1000.0):
            q, k, v, do = make_inputs(L, dtype, device)
            q = (q.float() * mult).to(q.dtype)
            r64 = reference(q, k, v, do, torch.float64)
            for impl, fn in (("dense_stable", dense_attention),
                             ("dense_naive_no_max_subtraction", lambda a, b, c: dense_attention(a, b, c, stable=False)),
                             ("tiled", impl_fn("tiled")), ("sdpa_default", impl_fn("sdpa_default"))):
                with torch.no_grad():
                    o = fn(q, k, v)
                e = errors((o,), r64[:1])
                out["extreme_scores"].append({"dtype": dtype, "q_multiplier": mult, "impl": impl,
                                              "max_abs_score": float(((q.double() @ k.double().transpose(-1, -2))
                                                                      * C.A_DH ** -0.5).abs().max()), **e})
            _free(device)
    return out


def storage_table():
    rows = []
    for L in C.A_LENGTHS:
        for dtype, eb in (("float32", 4), ("float16", 2)):
            rows.append({"L": L, "dtype": dtype, "tile": C.A_TILE,
                         **tiled_storage_bytes(C.A_B, C.A_H, L, C.A_DH, C.A_TILE, eb)})
    return rows


# ============================================================================ a_bench
def _stats(xs):
    return {"mean_ms": statistics.mean(xs), "std_ms": statistics.pstdev(xs), "median_ms": statistics.median(xs),
            "min_ms": min(xs), "all_ms": xs}


def _measure(fn, device, warmup, reps):
    cuda = torch.device(device).type == "cuda"
    for _ in range(warmup):
        fn()
    _sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() if cuda else 0
    xs = []
    for _ in range(reps):
        _sync(device)
        t = time.perf_counter()
        fn()
        _sync(device)
        xs.append(1000 * (time.perf_counter() - t))
    rec = _stats(xs)
    if cuda:
        rec["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
        rec["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
        rec["peak_allocated_above_inputs_MiB"] = (torch.cuda.max_memory_allocated() - base) / 2**20
    return rec


BENCH_IMPLS = ("dense", "tiled") + tuple(f"sdpa_{b}" for b in C.A_SDPA_BACKENDS)


def bench(device, log=print, done=None, sink=None):
    """Yields one row per (L, dtype, impl); `done` = set of keys already measured (resume)."""
    for L in C.A_LENGTHS:
        for dtype in C.A_DTYPES:
            for impl in BENCH_IMPLS:
                key = f"{L}|{dtype}|{impl}"
                if done and key in done:
                    continue
                q, k, v, do = make_inputs(L, dtype, device)
                fn = impl_fn(impl)
                row = {"key": key, "L": L, "dtype": dtype, "impl": impl, "B": C.A_B, "H": C.A_H, "d": C.A_DH,
                       "unit": "milliseconds", "warmup": C.A_WARMUP, "reps": C.A_REPS,
                       "impl_note": {"dense": "explicit L x L scores in input dtype",
                                     "tiled": f"pure-PyTorch online-softmax tiles ({C.A_TILE}); autograd backward "
                                              "stores every tile's intermediates; NOT a fused kernel"}.get(
                                         impl, "torch scaled_dot_product_attention")}
                for phase in ("forward", "forward_backward"):
                    try:
                        if phase == "forward":
                            def f():
                                with torch.no_grad():
                                    fn(q, k, v)
                        else:
                            qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))

                            def f():
                                qg.grad = kg.grad = vg.grad = None
                                fn(qg, kg, vg).backward(do)
                        row[phase] = {"status": "ok", **_measure(f, device, C.A_WARMUP, C.A_REPS)}
                    except RuntimeError as e:
                        row[phase] = {"status": "oom" if is_oom(e) else f"unsupported: {str(e)[:300]}"}
                    _free(device)
                del q, k, v, do
                _free(device)
                if sink:
                    sink(row)
                log(f"  bench {key}: fwd={row['forward']['status']} fwdbwd={row['forward_backward']['status']}")


def sdpa_backend_probe(device):
    """Which SDPA kernel actually runs: forced-backend availability + kernel names of the default dispatch."""
    out = {"torch_flags": {}, "forced": [], "default_dispatch_kernels": []}
    if torch.device(device).type != "cuda":
        out["note"] = "no CUDA device"
        return out
    for f in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"):
        if hasattr(torch.backends.cuda, f):
            out["torch_flags"][f] = bool(getattr(torch.backends.cuda, f)())
    from torch.profiler import ProfilerActivity, profile
    for L in (1024, C.A_LENGTHS[-1]):
        for dtype in C.A_DTYPES:
            q, k, v, _ = make_inputs(L, dtype, device)
            for b in C.A_SDPA_BACKENDS[1:]:
                try:
                    with torch.no_grad():
                        sdpa_attention(q, k, v, backend=b)
                    st = "ok"
                except RuntimeError as e:
                    st = f"unsupported: {str(e)[:300]}"
                out["forced"].append({"L": L, "dtype": dtype, "backend": b, "status": st})
            for phase in ("forward", "forward_backward"):
                qg, kg, vg = (t.clone().requires_grad_(phase != "forward") for t in (q, k, v))
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    o = sdpa_attention(qg, kg, vg)
                    if phase != "forward":
                        o.sum().backward()
                    _sync(device)
                evs = prof.key_averages()
                names = sorted({e.key for e in evs if str(getattr(e, "device_type", "")).endswith("CUDA")}) or \
                    sorted({e.key for e in evs})
                low = " ".join(names).lower()
                kind = ("flash" if "flash" in low else "cudnn" if "cudnn" in low else
                        "efficient" if ("fmha" in low or "cutlass" in low or "efficient" in low) else "math")
                out["default_dispatch_kernels"].append({"L": L, "dtype": dtype, "phase": phase,
                                                        "inferred_backend": kind, "cuda_kernels": names[:40]})
            _free(device)
    return out
