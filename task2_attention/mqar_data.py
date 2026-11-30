"""MQAR data: frozen development/test files from atml-pa4-datasets and deterministic training streams
built with the supplied generator (`scripts/mqar_generator.py::make_example`). Nothing here alters the
generator; the frozen test/dev rows are only read.

Training stream for seed s and cell (K, regime): generator indices [(s-6304)*N, (s-6303)*N) of the
'train' split, N = 32 x 4500 = 144,000, so seeds see disjoint data and every architecture at a seed sees
the same sequences. Each run uses each sequence exactly once, in a seed-specific order.
"""
from __future__ import annotations

import collections
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from . import config as C

_GEN = {}


def load_generator(root):
    root = str(Path(root).resolve())
    if root not in _GEN:
        spec = importlib.util.spec_from_file_location(f"mqar_generator_{len(_GEN)}",
                                                      Path(root) / "scripts" / "mqar_generator.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _GEN[root] = mod
    return _GEN[root]


def read_jsonl(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stream_start(seed):
    return (seed - C.SEED) * C.B_STREAM_LEN


def to_arrays(rows):
    k = rows[0]["K"]
    assert all(r["K"] == k for r in rows)
    return {"tokens": np.array([r["tokens"] for r in rows], dtype=np.uint8),
            "qpos": np.array([r["query_positions"] for r in rows], dtype=np.int16),
            "answers": np.array([r["answer_ids"] for r in rows], dtype=np.uint8),
            "src": np.array([r["source_positions"] for r in rows], dtype=np.int16),
            "dist": np.array([r["distances"] for r in rows], dtype=np.int16),
            "ids": np.array([r["id"] for r in rows])}


def frozen_cells(root, split, per_cell=None):
    """{(K, regime): arrays} for the frozen 'test' or 'development' file (in file order)."""
    rows = read_jsonl(Path(root) / "data" / "mqar" / f"mqar_{split}.jsonl.gz")
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["K"], r["regime"])].append(r)
    out = {}
    for key, rs in sorted(cells.items()):
        if per_cell:
            rs = rs[:per_cell]
        out[key] = to_arrays(rs)
    return out


def _gen_chunk(args):
    root, split, k, regime, start, count = args
    gen = load_generator(root)
    return to_arrays([gen.make_example(split, k, regime, i) for i in range(start, start + count)])


def build_stream(root, k, regime, seed, path, n=None, workers=1, chunk=4000):
    """Generate and cache the training stream of one (K, regime, seed)."""
    path = Path(path)
    if path.exists():
        return path
    n = n or C.B_STREAM_LEN
    start = stream_start(seed)
    jobs = [(str(root), "train", k, regime, start + s, min(chunk, n - s)) for s in range(0, n, chunk)]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_gen_chunk, jobs)
    else:
        parts = [_gen_chunk(j) for j in jobs]
    arr = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arr, start=start, seed=seed)
    tmp.replace(path)
    return path


def load_stream(path, device):
    z = np.load(path)
    return {"tokens": torch.from_numpy(z["tokens"].astype(np.int64)).to(device),
            "qpos": torch.from_numpy(z["qpos"].astype(np.int64)).to(device),
            "answers": torch.from_numpy(z["answers"].astype(np.int64)).to(device),
            "start": int(z["start"])}


def cell_tensors(arr, device):
    return {k: torch.from_numpy(arr[k].astype(np.int64)).to(device) for k in ("tokens", "qpos", "answers", "src", "dist")}


# ----------------------------------------------------------------------------- invariant checks
def generator_checks(root, n_train_sample=256):
    """Run the supplied invariant checks plus the brief's regime constraints on frozen and sampled data."""
    gen = load_generator(root)
    report = {"files": {}, "cells": {}}
    for split in ("test", "development"):
        p = Path(root) / "data" / "mqar" / f"mqar_{split}.jsonl.gz"
        rows = read_jsonl(p)
        report["files"][split] = {"path": str(p.relative_to(root)), "sha256": sha256(p), "rows": len(rows)}
        mismatch = 0
        for r in rows:
            gen.validate(r)
            idx = int(r["id"].rsplit("-", 1)[1])
            if r != gen.make_example(split, r["K"], r["regime"], idx):
                mismatch += 1
        report["files"][split]["regenerated_mismatches"] = mismatch
        assert mismatch == 0, f"{split}: frozen rows do not reproduce"
        _regime_stats(rows, report["cells"], split)
    train_rows = []
    for k in C.B_KS:
        for regime in C.B_REGIMES:
            for i in range(n_train_sample):
                ex = gen.make_example("train", k, regime, i)
                gen.validate(ex)
                train_rows.append(ex)
    _regime_stats(train_rows, report["cells"], "train_sample")
    test_tokens = {tuple(r["tokens"]) for r in read_jsonl(Path(root) / "data" / "mqar" / "mqar_test.jsonl.gz")}
    report["train_sample_overlap_with_test"] = sum(tuple(r["tokens"]) in test_tokens for r in train_rows)
    return report


def _regime_stats(rows, out, split):
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["K"], r["regime"])].append(r)
    for (k, regime), rs in sorted(by.items()):
        d = np.concatenate([np.array(r["distances"]) for r in rs])
        # answer values never appear in filler positions (only at source+1 / nowhere else)
        leaks = 0
        for r in rs:
            vals = set(r["answer_ids"])
            allowed = {s + 1 for s in r["source_positions"]}
            leaks += sum(1 for i, t in enumerate(r["tokens"]) if t in vals and i not in allowed)
        n_q = sum(len(r["query_positions"]) for r in rs)
        rec = {"n_seq": len(rs), "n_queries": n_q, "queries_per_seq": n_q / len(rs),
               "dist_min": int(d.min()), "dist_max": int(d.max()), "dist_mean": float(d.mean()),
               "frac_dist_not_div4": float((d % 4 != 0).mean()), "frac_dist_eq_128": float((d == 128).mean()),
               "answer_value_leaks_in_filler": leaks,
               "hist_bins": {f"[{a},{b})": int(((d >= a) & (d < b)).sum()) for a, b in C.B_DIST_BINS}}
        if regime == "near":
            assert d.max() < 64
        if regime == "far":
            assert d.min() >= 128 and d.max() <= 250
        assert leaks == 0
        out[f"{split}/K{k}/{regime}"] = rec
