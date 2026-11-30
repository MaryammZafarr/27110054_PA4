"""Timed speculative vs target-only generation (batch 1) and isolated per-step costs.

Every timed part is bracketed by CUDA synchronisation (`lm.Timer`). A speculative run reports prefill, the
four per-round parts (draft proposal, target verification, acceptance/residual sampling, cache rollback /
advancement) and host overhead = wall - prefill - sum of parts. Each (draft, gamma, rep, prompt) pairs one
speculative run with an adjacent target-only run of the same prompt, seed and cap; their order alternates.
"""
from __future__ import annotations

import math
import statistics

import torch

from . import config as C
from .lm import HFLM, Timer, generate_one, make_gen
from .spec_sampler import speculative_generate


def _peak_reset(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak(device):
    return torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None


def run_spec(tlm, dlm, ids, gamma, cap, seed, device, ignore_eos=False):
    _peak_reset(device)
    timer = Timer(device)
    t0 = timer.now()
    r = speculative_generate(tlm, dlm, ids, gamma, cap, make_gen(seed, device), ignore_eos=ignore_eos, timer=timer)
    wall = 1e3 * (timer.now() - t0)
    st = r["stats"]
    parts = {k: sum(x.get(k, 0.0) for x in r["rounds"]) for k in ("draft_ms", "verify_ms", "accept_ms", "cache_ms")}
    prefill = 1e3 * timer.t.get("prefill", 0.0)
    n = st["output_tokens"]
    row = dict(mode="spec", output_tokens=n, termination=st["termination"], wall_ms=wall, prefill_ms=prefill,
               decode_ms=wall - prefill, host_ms=wall - prefill - sum(parts.values()), **parts,
               tokens_per_s=1e3 * n / wall if wall else None,
               decode_tokens_per_s=1e3 * n / (wall - prefill) if wall > prefill else None,
               peak_allocated_MiB=_peak(device),
               **{k: st[k] for k in ("proposed", "examined", "accepted", "rounds", "target_passes", "draft_passes",
                                     "bonus", "residual_samples", "one_token_rounds", "full_accept_rounds",
                                     "accept_by_pos")})
    row["accepted_per_examined"] = st["accepted"] / st["examined"] if st["examined"] else None
    row["accepted_per_proposed"] = st["accepted"] / st["proposed"] if st["proposed"] else None
    row["mean_accepted_prefix"] = st["accepted"] / st["rounds"] if st["rounds"] else None
    row["target_passes_per_token"] = st["target_passes"] / n if n else None
    return row, r["rounds"], r["tokens"]


def run_target(tlm, ids, cap, seed, device, ignore_eos=False):
    _peak_reset(device)
    timer = Timer(device)
    t0 = timer.now()
    g = generate_one(tlm, ids, cap, make_gen(seed, device), ignore_eos=ignore_eos, timer=timer)
    wall = 1e3 * (timer.now() - t0)
    n = len(g["tokens"])
    prefill, fwd, smp = (1e3 * timer.t.get(k, 0.0) for k in ("prefill", "forward", "sample"))
    row = dict(mode="target", output_tokens=n, termination=g["termination"], wall_ms=wall, prefill_ms=prefill,
               decode_ms=wall - prefill, forward_ms=fwd, sample_ms=smp, host_ms=wall - prefill - fwd - smp,
               tokens_per_s=1e3 * n / wall if wall else None,
               decode_tokens_per_s=1e3 * n / (wall - prefill) if wall > prefill else None,
               target_passes=g["forward_passes"], target_passes_per_token=g["forward_passes"] / n if n else None,
               peak_allocated_MiB=_peak(device))
    return row, g["tokens"]


def warmup(tlm, dlm, prompts, gamma, device):
    for p in prompts[:C.BENCH_WARMUP_PROMPTS]:
        run_spec(tlm, dlm, p["ids"], gamma, C.BENCH_WARMUP_CAP, 0, device)
        run_target(tlm, p["ids"], C.BENCH_WARMUP_CAP, 0, device)


def bench_block(target, draft, draft_name, prompts, gamma, rep, cap, device, done, sink, rounds_sink,
                ignore_eos=False, tag="main", draft_autocast=False):
    """One (draft, gamma, rep) block over `prompts`; skips prompts in `done`; rows go to `sink`."""
    todo = [p for p in prompts if (draft_name, gamma, rep, p["id"]) not in done]
    if not todo:
        return
    tlm, dlm = HFLM(target), HFLM(draft, autocast=draft_autocast)
    warmup(tlm, dlm, prompts, gamma, device)
    gi = C.GAMMAS.index(gamma) if gamma in C.GAMMAS else 0
    for p in todo:
        seed = C.SEED + 1000 * rep + p["index"]
        spec_first = (p["index"] + rep + gi) % 2 == 0
        res = {}
        for mode in (("spec", "target") if spec_first else ("target", "spec")):
            if mode == "spec":
                res["spec"] = run_spec(tlm, dlm, p["ids"], gamma, cap, seed, device, ignore_eos)
            else:
                res["target"] = run_target(tlm, p["ids"], cap, seed, device, ignore_eos)
        srow, rounds, stoks = res["spec"]
        trow, ttoks = res["target"]
        key = dict(tag=tag, draft=draft_name, gamma=gamma, rep=rep, prompt_id=p["id"], index=p["index"],
                   domain=p["domain"], workload=p["workload"], seed=seed, cap=cap, ignore_eos=ignore_eos,
                   order="spec_first" if spec_first else "target_first", prompt_len=len(p["ids"]))
        sink([dict(key, **srow, tokens=stoks), dict(key, **trow, tokens=ttoks)])
        rounds_sink([dict(draft=draft_name, gamma=gamma, rep=rep, prompt_id=p["id"], round=i, **r)
                     for i, r in enumerate(rounds)])


# ---------------------------------------------------------------------------------------------- isolated costs
def _time(fn, device, warm, reps):
    timer = Timer(device)
    for _ in range(warm):
        fn()
    xs = []
    for _ in range(reps):
        t0 = timer.now()
        fn()
        xs.append(1e3 * (timer.now() - t0))
    return {"median_ms": statistics.median(xs), "mean_ms": statistics.fmean(xs),
            "std_ms": statistics.pstdev(xs), "min_ms": min(xs), "reps": reps, "warmup": warm, "unit": "ms",
            "all_ms": xs}


def isolated_costs(target, draft, base_ids, device, draft_autocast=False):
    """Per-step decode cost of each model and target verification of gamma+1 tokens at fixed context lengths.

    For each length L the cache holds L tokens (the prompt tokens repeated); every timed call appends tokens
    and is immediately cropped back to L, so all repetitions see the same shapes.
    """
    rows = []
    for L in C.COST_LENGTHS:
        ids = (base_ids * math.ceil((L + 8) / len(base_ids)))[: L + 8]
        row = {"context_len": L}
        for name, model, ac in (("target", target, False), ("draft", draft, draft_autocast)):
            lm = HFLM(model, autocast=ac)
            row[f"{name}_prefill"] = _time(lambda: lm.prefill(ids[:L]), device, C.COST_WARMUP, C.COST_REPS)
            lm.prefill(ids[:L])

            def step(k):
                lm.step(ids[L:L + k])
                lm.crop(L)
            row[f"{name}_step"] = _time(lambda: step(1), device, C.COST_WARMUP, C.COST_REPS)
            if name == "target":
                for g in C.GAMMAS:
                    row[f"target_verify_g{g}"] = _time(lambda: step(g + 1), device, C.COST_WARMUP, C.COST_REPS)
        t1 = row["target_step"]["median_ms"]
        row["c"] = row["draft_step"]["median_ms"] / t1
        for g in C.GAMMAS:
            row[f"v_g{g}"] = row[f"target_verify_g{g}"]["median_ms"] / t1
        rows.append(row)
    return rows


def predicted_speedup(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma, c, v):
    """Smallest alpha in [0, 1] with 1 + sum_j alpha^j > gamma c + v; None if no such alpha exists."""
    rhs = gamma * c + v
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - rhs  # noqa: E731
    if f(0.0) > 0:
        return 0.0
    if f(1.0) <= 0:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
    return hi
