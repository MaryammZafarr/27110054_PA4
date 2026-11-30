"""Tables (csv + md), paired bootstrap intervals, figures and qualitative cases for Task 2.

    python -m task2_attention.analyze_task2 --out results/task2

Reads only saved result files, so it runs without a GPU. Each part is skipped if its results are missing.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET, RED, GREEN, GRAY, INK = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#d63031",
                                                     "#6ab04c", "#8a8a8a", "#191919")
KIND_COLOR = {"dense": BLUE, "window": ORANGE, "dilated": VIOLET, "linear": AQUA, "hybrid": RED}
POLICY_COLOR = {"fp16_full": GRAY, "evict_sink_recent": ORANGE, "evict_question": BLUE, "int4_tokenwise": VIOLET,
                "int4_kivi": AQUA, "hybrid_int2": RED}
PRIMARY = "primary result"
POSTHOC = "POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition)"


# ----------------------------------------------------------------------------- io helpers
def _jl(p):
    p = Path(p)
    if not p.exists():
        return []
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def _j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
            return f"{x:.3e}"
        return f"{x:.{nd}f}"
    return str(x)


def write_table(out, name, rows, cols, title=None, note=None):
    if not rows:
        return
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c) for c in cols])
    lines = []
    if title:
        lines.append(f"### {title}\n")
    if note:
        lines.append(f"{note}\n")
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    (tdir / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fig(out, name):
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    plt.savefig(d / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def paired_bootstrap(diff, B=C.BOOTSTRAP_RESAMPLES, seed=C.SEED):
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(B, len(diff)))
    bs = diff[idx].mean(1)
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ============================================================================ Part A
def part_a(out):
    pa = out / "partA"
    corr = _jl(pa / "correctness.jsonl")
    if corr:
        cols = ["L", "dtype", "impl", "status", "out_rel_fro_err", "out_max_abs_err", "dq_rel_fro_err",
                "dk_rel_fro_err", "dv_rel_fro_err", "dq_max_abs_err", "out_finite", "dq_finite"]
        write_table(out, "partA_errors", corr, cols, "Output / gradient error vs dense FP32 reference",
                    "reference = row-blocked dense FP32; 'reference_fp32_vs_fp64' = error floor of the FP32 reference")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, f, t in ((axes[0], "out_rel_fro_err", "output"), (axes[1], "dq_rel_fro_err", "dQ gradient")):
            for impl, col in (("dense", BLUE), ("tiled", ORANGE), ("sdpa_default", AQUA),
                              ("reference_fp32_vs_fp64", GRAY)):
                for dtype, ls in (("float32", "-"), ("float16", "--")):
                    rs = [r for r in corr if r["impl"] == impl and r["dtype"] == dtype and r.get(f) is not None]
                    if rs:
                        ax.plot([r["L"] for r in rs], [max(r[f], 1e-12) for r in rs], ls, marker="o", color=col,
                                label=f"{impl} {dtype}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("sequence length L")
            ax.set_ylabel(f"relative Frobenius error ({t})")
            ax.set_title(f"{t} vs dense FP32 reference (B=2, H=4, d=64)")
        axes[1].legend(fontsize=7)
        _fig(out, "A1_errors")
    bench = _jl(pa / "bench.jsonl")
    if bench:
        rows = []
        for r in bench:
            rec = {"L": r["L"], "dtype": r["dtype"], "impl": r["impl"]}
            for ph in ("forward", "forward_backward"):
                p = r[ph]
                rec[f"{ph}_status"] = p["status"]
                for k in ("mean_ms", "std_ms", "peak_allocated_MiB", "peak_reserved_MiB"):
                    rec[f"{ph}_{k}"] = p.get(k)
            rows.append(rec)
        cols = ["L", "dtype", "impl"] + [f"{ph}_{k}" for ph in ("forward", "forward_backward")
                                         for k in ("status", "mean_ms", "std_ms", "peak_allocated_MiB",
                                                   "peak_reserved_MiB")]
        write_table(out, "partA_bench", rows, cols, "Attention latency (ms, mean/std of 10 warmed reps) and memory",
                    "forward = torch.no_grad forward only; forward_backward = forward + backward w.r.t. Q,K,V. "
                    "'tiled' is a pure-PyTorch online-softmax reference with autograd backward, not a fused kernel.")
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        impls = [("dense", BLUE), ("tiled", ORANGE), ("sdpa_default", AQUA), ("sdpa_math", GRAY),
                 ("sdpa_efficient", VIOLET), ("sdpa_flash", RED), ("sdpa_cudnn", GREEN)]
        for j, ph in enumerate(("forward", "forward_backward")):
            for impl, col in impls:
                for dtype, ls in (("float32", "-"), ("float16", "--")):
                    rs = [r for r in bench if r["impl"] == impl and r["dtype"] == dtype and r[ph]["status"] == "ok"]
                    if rs:
                        axes[0, j].plot([r["L"] for r in rs], [r[ph]["mean_ms"] for r in rs], ls, marker="o",
                                        color=col, label=f"{impl} {dtype}")
                        axes[1, j].plot([r["L"] for r in rs], [r[ph].get("peak_allocated_MiB") or 0 for r in rs], ls,
                                        marker="o", color=col, label=f"{impl} {dtype}")
            for i, yl in enumerate(("latency (ms)", "peak allocated GPU memory (MiB)")):
                axes[i, j].set_xscale("log", base=2)
                axes[i, j].set_yscale("log")
                axes[i, j].set_xlabel("sequence length L")
                axes[i, j].set_ylabel(yl)
                axes[i, j].set_title(ph.replace("_", " + "))
        axes[0, 1].legend(fontsize=6, ncol=2)
        _fig(out, "A2_latency_memory")
    probe = _j(pa / "sdpa_backends.json")
    if probe:
        rows = [{"L": r["L"], "dtype": r["dtype"], "backend": r["backend"], "status": r["status"][:120]}
                for r in probe.get("forced", [])]
        rows += [{"L": r["L"], "dtype": r["dtype"], "backend": f"default ({r['phase']})",
                  "status": f"dispatched -> {r['inferred_backend']}"} for r in probe.get("default_dispatch_kernels", [])]
        write_table(out, "partA_backends", rows, ["L", "dtype", "backend", "status"],
                    "SDPA backends on this GPU (forced) and the default dispatch (from profiler kernel names)")
    ec = _j(pa / "edge_cases.json")
    if ec:
        write_table(out, "partA_edge_all_masked", ec["all_masked_rows"],
                    ["dtype", "impl", "status", "convention", "masked_rows_output_max_abs", "masked_rows_output_nan",
                     "outputs_finite", "grads_finite"], "Edge case: rows with no permitted key")
        write_table(out, "partA_edge_extreme", ec["extreme_scores"],
                    ["dtype", "q_multiplier", "impl", "max_abs_score", "out_rel_fro_err", "out_finite"],
                    "Edge case: extreme scores (Q multiplied), error vs FP64 dense reference")
    cz = _j(pa / "causality.json")
    if cz:
        write_table(out, "partA_causality", cz, ["dtype", "impl", "L", "perturbed_from",
                                                 "max_abs_change_at_or_before_i0", "max_abs_change_after_i0"],
                    "Causality: perturb K,V after position i0; earlier outputs must not change")
    ts = _jl(pa / "tile_sweep.jsonl")
    if ts:
        write_table(out, "partA_tile_sweep", ts, ["L", "dtype", "tile", "backward_checked", "out_rel_fro_err",
                                                  "out_max_abs_err", "dq_rel_fro_err"], "Tiled attention: tile sizes")
    st = _j(pa / "intermediate_storage.json")
    if st:
        write_table(out, "partA_intermediate_storage", st, ["L", "dtype", "tile", "dense_scores_bytes",
                                                            "dense_scores_plus_probs_bytes", "tiled_tile_scores_bytes",
                                                            "tiled_running_stats_bytes"],
                    "Theoretical forward intermediates (bytes); measured peaks are in partA_bench")


# ============================================================================ Part B
def _config_key(s):
    if s["kind"] == "hybrid":
        return f"b3_hybrid_l{s['n_local']}w{s['local_w']}_{s['regime']}_K{s['K']}"
    return f"{s['kind']}_{s['regime']}_K{s['K']}"


def load_runs(out):
    runs = {}
    for d in sorted((out / "partB" / "runs").glob("*")):
        s = _j(d / "train_summary.json")
        if s is None:
            continue
        runs[d.name] = {"dir": d, "summary": s, "spec": _j(d / "spec.json"), "test": _j(d / "test_summary.json"),
                        "posthoc": _j(d / "posthoc_summary.json"), "dev": _jl(d / "dev_curve.jsonl"),
                        "log": _jl(d / "train_log.jsonl"), "config": _config_key(s)}
    return runs


def _q(run, tag=None):
    p = run["dir"] / ("test_queries.npz" if tag is None else f"posthoc_queries_{tag}.npz")
    return np.load(p) if p.exists() else None


def _cell_mask(q, k, regime):
    return (q["K"] == k) & (q["regime"] == C.B_REGIMES.index(regime))


def _per_seq(q, k, regime):
    m = _cell_mask(q, k, regime)
    seq, cor = q["seq"][m], q["correct"][m].astype(float)
    n = seq.max() + 1
    return np.bincount(seq, cor, minlength=n) / np.bincount(seq, minlength=n)


def part_b(out):
    runs = load_runs(out)
    if not runs:
        return
    rows = []
    order = {"dense": 0, "window": 1, "linear": 2, "dilated": 3, "hybrid": 4}
    for name, r in sorted(runs.items(), key=lambda kv: (order[kv[1]["summary"]["kind"]], kv[0])):
        s = r["summary"]
        rows.append({k: s.get(k) for k in ("name", "kind", "regime", "K", "seed", "n_params", "updates",
                                           "ms_per_update", "train_time_s", "peak_allocated_MiB",
                                           "final_dev_acc_trained_cell", "did_not_learn", "nonfinite_skipped_updates",
                                           "resumed_from_step")})
    write_table(out, "partB_runs", rows, list(rows[0].keys()), "Every trained run (dense gate first)",
                f"did_not_learn: final dev accuracy on the trained cell < {C.DID_NOT_LEARN_FACTOR} x 1/K (flag only)")
    by_cfg = defaultdict(list)
    for r in runs.values():
        if r["test"]:
            by_cfg[r["config"]].append(r)
    cells = [(k, g) for g in C.B_REGIMES for k in C.B_KS]
    acc_rows = []
    for cfg, rs in sorted(by_cfg.items()):
        rec = {"config": cfg, "trained_K": rs[0]["summary"]["K"], "train_regime": rs[0]["summary"]["regime"],
               "seeds": len(rs)}
        for k, g in cells:
            a = [x["test"][f"K{k}/{g}"]["acc"] for x in rs]
            rec[f"K{k}_{g}"] = f"{np.mean(a):.3f}±{np.std(a):.3f}"
        acc_rows.append(rec)
    write_table(out, "partB_accuracy", acc_rows, ["config", "trained_K", "train_regime", "seeds"] +
                [f"K{k}_{g}" for k, g in cells], "MQAR test accuracy, mean±std over seeds (1,024 sequences/cell)",
                "chance: label space 1/64 = 0.0156; random choice among the K values in the example = 1/K "
                "(K=4: 0.25, K=8: 0.125, K=16: 0.0625)")
    # distance bins at the trained K, pooled over the three test regimes
    bin_rows = []
    for cfg, rs in sorted(by_cfg.items()):
        K = rs[0]["summary"]["K"]
        rec = {"config": cfg, "test_K": K}
        for a, b in C.B_DIST_BINS:
            vals, n = [], 0
            for x in rs:
                q = _q(x)
                m = (q["K"] == K) & (q["dist"] >= a) & (q["dist"] < b)
                vals.append(q["correct"][m].mean() if m.any() else np.nan)
                n = int(m.sum())
            rec[f"[{a},{b})"] = f"{np.nanmean(vals):.3f}±{np.nanstd(vals):.3f}"
            rec[f"n[{a},{b})"] = n
        for g in C.B_REGIMES:
            a_ = [x["test"][f"K{K}/{g}"]["acc"] for x in rs]
            rec[g] = f"{np.mean(a_):.3f}±{np.std(a_):.3f}"
        bin_rows.append(rec)
    write_table(out, "partB_distance_bins", bin_rows, list(bin_rows[0].keys()),
                "Accuracy by source-query distance (known source position), at the trained K, all test regimes pooled")
    # dilated alignment: value distance (query - (source+1)) mod 4
    al_rows = []
    for cfg, rs in sorted(by_cfg.items()):
        K = rs[0]["summary"]["K"]
        rec = {"config": cfg, "test_K": K}
        for mod in range(4):
            v = []
            for x in rs:
                q = _q(x)
                m = (q["K"] == K) & (((q["dist"] - 1) % 4) == mod) & (q["dist"] >= 64)
                v.append(q["correct"][m].mean() if m.any() else np.nan)
            rec[f"valdist_mod4={mod} (dist>=64)"] = f"{np.nanmean(v):.3f}"
        al_rows.append(rec)
    write_table(out, "partB_offset_alignment", al_rows, list(al_rows[0].keys()),
                "Accuracy by alignment of the value-token distance with the dilation stride 4 (distances >= 64)")
    # mask controls (train-vs-test) + post-hoc top-k diagnostic
    mc = []
    for cfg, rs in sorted(by_cfg.items()):
        if not rs[0]["summary"]["kind"] == "dense":
            continue
        K, reg = rs[0]["summary"]["K"], rs[0]["summary"]["regime"]
        for ov in [None, "window_test"] + [f"topk:{k}" for k in C.B_POSTHOC_TOPK]:
            rec = {"model": cfg, "test_time_attention": ov or "as trained (dense)",
                   "label": PRIMARY if ov is None else (POSTHOC if ov.startswith("topk") else
                                                       "isolation control (train dense, test W=64)")}
            for g in C.B_REGIMES:
                a = [(x["test"] if ov is None else x["posthoc"][ov])[f"K{K}/{g}"]["acc"] for x in rs if
                     ov is None or x["posthoc"]]
                rec[f"K{K}_{g}"] = f"{np.mean(a):.3f}±{np.std(a):.3f}" if a else ""
            mc.append(rec)
        wcfg = f"window_{reg}_K{K}"
        if wcfg in by_cfg:
            rec = {"model": wcfg, "test_time_attention": "trained with W=64 (separately trained)", "label": PRIMARY}
            for g in C.B_REGIMES:
                a = [x["test"][f"K{K}/{g}"]["acc"] for x in by_cfg[wcfg]]
                rec[f"K{K}_{g}"] = f"{np.mean(a):.3f}±{np.std(a):.3f}"
            mc.append(rec)
    if mc:
        cols = ["model", "test_time_attention", "label"] + sorted({c for r in mc for c in r if c.startswith("K")})
        write_table(out, "partB_mask_controls", mc, cols, "Train-versus-test mask controls (test accuracy, mean±std)",
                    "top-k rows are post-hoc diagnostics on the trained dense models: every score is computed "
                    "densely, then only the k largest per query enter the softmax")
    # paired bootstrap over test sequences (per-sequence accuracy averaged over seeds)
    pairs = [("window_mixed_K16", "dense_mixed_K16", "window_test", "mixed"),
             ("window_mixed_K16", "dense_mixed_K16", "window_test", "near"),
             ("window_near_K16", "dense_near_K16", None, "near"),
             ("linear_mixed_K16", "dense_mixed_K16", None, "mixed"), ("linear_mixed_K4", "dense_mixed_K4", None, "mixed"),
             ("dilated_mixed_K16", "window_mixed_K16", None, "mixed"), ("dilated_mixed_K16", "dense_mixed_K16", None,
                                                                        "mixed"),
             ("dilated_mixed_K16", "dilated_mixed_K16", None, "far")]
    b3 = [c for c in by_cfg if c.startswith("b3_hybrid")]
    for c in b3:
        pairs += [(c, "linear_mixed_K16", None, "mixed"), (c, "linear_mixed_K16", None, "far"),
                  (c, "dense_mixed_K16", None, "mixed")]
    bs_rows = []
    for a, b, ov, g in pairs:
        if a not in by_cfg or b not in by_cfg or (a == b):
            continue
        K = by_cfg[a][0]["summary"]["K"]

        def seqacc(rs, tag=None):
            arr = [_per_seq(_q(x, tag), K, g) for x in rs if _q(x, tag) is not None]
            return np.mean(arr, 0) if arr else None
        A_, B_ = seqacc(by_cfg[a]), seqacc(by_cfg[b], ov.replace(":", "") if ov else None)
        if A_ is None or B_ is None:
            continue
        m, lo, hi = paired_bootstrap(A_ - B_)
        bs_rows.append({"comparison": f"{a} - {b}{' [' + ov + ']' if ov else ''}", "test_cell": f"K{K}/{g}",
                        "diff_acc_pp": 100 * m, "ci95_lo_pp": 100 * lo, "ci95_hi_pp": 100 * hi, "n_seq": len(A_)})
    write_table(out, "partB_bootstrap", bs_rows, ["comparison", "test_cell", "diff_acc_pp", "ci95_lo_pp",
                                                  "ci95_hi_pp", "n_seq"],
                f"Paired bootstrap over test sequences ({C.BOOTSTRAP_RESAMPLES} resamples; per-sequence accuracy "
                "averaged over seeds), percentage points")
    # resources: theoretical + measured
    th = _j(out / "partB" / "resources_theoretical.json")
    if th:
        meas = defaultdict(list)
        for r in runs.values():
            meas[r["summary"]["kind"] if r["summary"]["kind"] != "hybrid" else
                 f"hybrid_l{r['summary']['n_local']}w{r['summary']['local_w']}"].append(r["summary"])
        rr = []
        for t in th["rows"]:
            key = t["kind"] if t["kind"] != "hybrid" else None
            if key is None:
                n_l = sum(1 for x in t["max_candidate_positions_per_query_per_head"] if x < C.T)
                key = next((k for k in meas if k.startswith(f"hybrid_l{n_l}")), f"hybrid_l{n_l}")
            ms = meas.get(key, [])
            rr.append({"arch": key, "softmax_pairs_per_layer_T256": t["softmax_pairs_per_layer"],
                       "dense_causal_pairs_per_layer": t["dense_causal_pairs_per_layer"],
                       "max_candidates_per_query_per_head": t["max_candidate_positions_per_query_per_head"],
                       "state_values_per_layer": t["state_values_per_layer"],
                       "state_bytes_per_layer_fp32": t["state_bytes_per_layer_fp32"],
                       "state": t["state_description"],
                       "measured_ms_per_update": np.mean([m["ms_per_update"] for m in ms]) if ms else None,
                       "measured_train_peak_MiB": np.mean([m["peak_allocated_MiB"] or 0 for m in ms]) if ms else None,
                       "params": th["param_counts"].get(key)})
        write_table(out, "partB_resources", rr, list(rr[0].keys()),
                    "Theoretical (T=256) vs measured training cost per architecture",
                    "window/dilated/hybrid-local are executed as SDPA with a dense boolean mask, so the measured cost "
                    "is that of masked dense attention, not of a sparse kernel")
    reach = _j(out / "partB" / "reachability.json")
    if reach:
        rr = []
        for r in reach:
            rec = {"arch": r["kind"], "max_two_layer_span": r["max_two_layer_span"]}
            for c, v in r["per_cell"].items():
                if c.startswith("K16"):
                    rec[f"{c} reachable"] = v["frac_value_reachable_2layers"]
            rr.append(rec)
        write_table(out, "partB_reachability", rr, list(rr[0].keys()),
                    "Architectural access: fraction of K=16 test queries whose value token has any 2-layer path",
                    "W=64 two-layer window: max span 2(W-1) = 126, so far-regime values are unreachable by construction")
    sw = _jl(out / "partB" / "inference_sweep.jsonl")
    if sw:
        write_table(out, "partB_inference_sweep", sw, ["T", "op", "status", "mean_ms", "std_ms", "peak_allocated_MiB",
                                                       "mask_tensor_bytes", "prefix_tensor_bytes_theoretical", "impl"],
                    "Forward-only attention-layer sweep (fixed random embeddings, B=8, H=4, d=32, 10 warmed reps)")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for op, col in zip(C.B_SWEEP_OPS, (BLUE, ORANGE, VIOLET, AQUA, GREEN, RED)):
            rs = [r for r in sw if r["op"] == op and r["status"] == "ok"]
            if rs:
                axes[0].plot([r["T"] for r in rs], [r["mean_ms"] for r in rs], "-o", color=col, label=op)
                axes[1].plot([r["T"] for r in rs], [r.get("peak_allocated_MiB") or 0 for r in rs], "-o", color=col)
        for ax, yl in zip(axes, ("latency (ms)", "peak allocated (MiB)")):
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("sequence length T")
            ax.set_ylabel(yl)
        axes[0].legend(fontsize=7)
        axes[0].set_title("forward-only attention layer, measured")
        _fig(out, "B4_inference_sweep")
    _b_qualitative(out, by_cfg)
    _b_figures(out, by_cfg, runs)


def _b_qualitative(out, by_cfg):
    """Fixed rule (config): first 2 test sequences of K=16/mixed, every model trained at K=16, all seeds."""
    cfgs = [c for c in sorted(by_cfg) if by_cfg[c][0]["summary"]["K"] == 16]
    qs = {c: [(r["summary"]["seed"], _q(r)) for r in sorted(by_cfg[c], key=lambda r: r["summary"]["seed"])]
          for c in cfgs}
    qs = {c: [(s, q) for s, q in v if q is not None] for c, v in qs.items()}
    cfgs = [c for c in cfgs if qs[c]]
    if not cfgs:
        return
    lines = ["### Fixed qualitative MQAR cases (rule: first 2 test sequences of K=16/mixed, every model trained "
             "at K=16)\n",
             "Each cell: predicted value-token ID per seed (in seed order), `*` = wrong. src = key position, "
             "dist = query position - key position (the value token sits at src + 1).\n"]
    for seq in range(2):
        ref = qs[cfgs[0]][0][1]
        m = _cell_mask(ref, 16, "mixed") & (ref["seq"] == seq)
        lines.append(f"**test K16/mixed sequence {seq}**\n")
        lines.append("| qpos | src | dist | answer | " + " | ".join(cfgs) + " |")
        lines.append("|" + "---|" * (4 + len(cfgs)))
        for j in np.flatnonzero(m):
            cells = []
            for c in cfgs:
                cells.append("/".join(f"{int(q['pred'][j])}{'' if q['correct'][j] else '*'}" for _, q in qs[c]))
            lines.append(f"| {int(ref['qpos'][j])} | {int(ref['src'][j])} | {int(ref['dist'][j])} | "
                         f"{int(ref['answer'][j])} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "tables" / "partB_qualitative.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _b_figures(out, by_cfg, runs):
    cfgs = sorted(by_cfg)
    n = len(cfgs)
    if not n:
        return
    cols = 4
    nrows = math.ceil(n / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 3 * nrows), squeeze=False)
    for ax, cfg in zip(axes.flat, cfgs):
        for x in by_cfg[cfg]:
            ax.plot([l["step"] for l in x["log"]], [l["loss"] for l in x["log"]], color=KIND_COLOR[
                x["summary"]["kind"]], alpha=0.6, lw=0.8)
        ax2 = ax.twinx()
        K, g = by_cfg[cfg][0]["summary"]["K"], by_cfg[cfg][0]["summary"]["regime"]
        for x in by_cfg[cfg]:
            ax2.plot([d["step"] for d in x["dev"]], [d[f"K{K}/{g}"]["acc"] for d in x["dev"]], "k.-", lw=0.8)
        ax2.set_ylim(0, 1.02)
        ax.set_title(cfg, fontsize=8)
        ax.set_xlabel("update")
        ax.set_ylabel("train loss (color)", fontsize=7)
        ax2.set_ylabel("dev acc, trained cell (black)", fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    plt.tight_layout()
    _fig(out, "B1_learning_curves")
    # accuracy by K, per kind, per test regime
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, g in zip(axes, C.B_REGIMES):
        for cfg in cfgs:
            rs = by_cfg[cfg]
            s = rs[0]["summary"]
            if s["regime"] != "mixed" and not (s["kind"] == "window" and s["regime"] == "near"):
                continue
            ks = [k for k in C.B_KS]
            a = [np.mean([x["test"][f"K{k}/{g}"]["acc"] for x in rs]) for k in ks]
            ax.plot(ks, a, "-o", color=KIND_COLOR[s["kind"]], alpha=0.35 if s["K"] != 16 else 1.0,
                    label=f"{cfg}")
        ax.plot(C.B_KS, [1 / k for k in C.B_KS], ":", color=GRAY, label="1/K random choice")
        ax.axhline(1 / 64, color=GRAY, lw=0.6)
        ax.set_title(f"test regime: {g}")
        ax.set_xlabel("number of pairs K in the test set")
        ax.set_xticks(C.B_KS)
    axes[0].set_ylabel("accuracy (mean over seeds)")
    axes[2].legend(fontsize=6)
    _fig(out, "B2_accuracy_by_K")
    # distance-by-load heatmaps
    cols = 4
    nrows = math.ceil(n / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 2.6 * nrows), squeeze=False)
    for ax, cfg in zip(axes.flat, cfgs):
        M = np.full((len(C.B_KS), len(C.B_DIST_BINS)), np.nan)
        for i, k in enumerate(C.B_KS):
            for j, (a, b) in enumerate(C.B_DIST_BINS):
                v = []
                for x in by_cfg[cfg]:
                    q = _q(x)
                    m = (q["K"] == k) & (q["dist"] >= a) & (q["dist"] < b)
                    if m.any():
                        v.append(q["correct"][m].mean())
                M[i, j] = np.mean(v) if v else np.nan
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if M[i, j] < 0.6 else "black")
        tk = by_cfg[cfg][0]["summary"]["K"]
        ax.set_title(f"{cfg}\n(trained at K={tk})", fontsize=7)
        ax.set_yticks(range(len(C.B_KS)), [f"K={k}" + (" *" if k == tk else "") for k in C.B_KS], fontsize=7)
        ax.set_xticks(range(len(C.B_DIST_BINS)), [f"[{a},{b})" for a, b in C.B_DIST_BINS], fontsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="test accuracy (all regimes pooled)")
    _fig(out, "B3_distance_load_heatmap")


# ============================================================================ Part C
def part_c(out):
    pc = out / "partC"
    rows = _jl(pc / "results.jsonl")
    if rows:
        _c_tables(out, rows)
    _c_outlier(out)
    c1 = _j(pc / "c1_validation.json")
    if c1:
        rr = []
        for r in c1["cases"]:
            rr.append({"id": r["id"], "n_context": r["n_context"],
                       "full_vs_split_max_abs": r["full_vs_split"]["max_abs_logit_diff"],
                       "full_vs_split_max_kl": r["full_vs_split"]["max_kl"],
                       "full_vs_split_argmax_agree": r["full_vs_split"]["argmax_agree"],
                       "full_retention_reproduces_generate": r["full_retention_reproduces_generate"],
                       "evicted_vs_masked_max_abs": r["evicted_edit_vs_masked_full_forward"]["max_abs_logit_diff"],
                       "evicted_vs_masked_argmax_agree": r["evicted_edit_vs_masked_full_forward"]["argmax_agree"],
                       "scoring_vs_sdpa_rel_err": r["scoring_manual_vs_sdpa_max_rel_err"],
                       "int4_roundtrip_exact": r["int4_pack_roundtrip_exact"],
                       "finite": r["full_vs_split"]["finite"]})
        write_table(out, "partC_c1_validation", rr, list(rr[0].keys()), "C1: full-precision cache reference checks")
    cb = _jl(pc / "c5_codec_bench.jsonl")
    if cb:
        rr = []
        ok_keys = {(r["case"], r["batch"]) for r in cb if "layouts" in r}
        for r in cb:
            if "layouts" not in r:
                retried = (r["case"], r["batch"]) in ok_keys
                rr.append({"case": r["case"], "batch": r["batch"], "layout": "-",
                           "status": f"{r.get('status')} (direct batch prefill; "
                                     f"{'re-run below with a replicated batch-1 prefill' if retried else 'not re-run'})"})
                continue
            for l in r["layouts"]:
                rr.append({"case": r["case"], "context_len": r["context_len"], "batch": r["batch"],
                           "prefill": "replicated batch-1" if r.get("prefill") else "direct batch",
                           "layout": l["layout"], "serialized_bytes": l["serialized_bytes"],
                           "formula_bytes": l["formula_bytes"], "fp16_cache_bytes": r["fp16_cache_bytes"],
                           "pack_ms": l["pack"]["mean_ms"], "unpack_dequant_ms": l["unpack_dequant"]["mean_ms"],
                           "decode_step_fp16_ms": r["decode_step_fp16"]["mean_ms"],
                           "decode_step_with_unpack_ms": l["decode_step_with_unpack"]["mean_ms"],
                           "slowdown": l["decode_step_slowdown_vs_fp16"],
                           "peak_MiB_step_unpack": l["decode_step_with_unpack"].get("peak_allocated_MiB"),
                           "peak_MiB_step_fp16": r["decode_step_fp16"].get("peak_allocated_MiB"),
                           "reps": l["pack"]["reps"]})
        cols = list(dict.fromkeys(k for r in rr for k in r))
        write_table(out, "partC_codec", rr, cols,
                    "C5: packed-cache encode/decode and decode-step latency (ms, mean of 10 warmed reps)",
                    "decode_step_with_unpack = unpack + dequantise all layers + one-token forward with ordinary "
                    "SDPA on the dequantised FP16 cache")
        ok = [r for r in rr if "pack_ms" in r]
        if ok:
            fig, ax = plt.subplots(figsize=(11, 4))
            labels = [f"L{r['context_len']}\nB{r['batch']}\n{r['layout']}" for r in ok]
            x = np.arange(len(ok))
            w = 0.2
            for i, (k, col, lab) in enumerate((("pack_ms", BLUE, "pack"), ("unpack_dequant_ms", ORANGE, "unpack"),
                                               ("decode_step_fp16_ms", GRAY, "decode step FP16"),
                                               ("decode_step_with_unpack_ms", RED, "decode step + unpack"))):
                ax.bar(x + (i - 1.5) * w, [r[k] for r in ok], w, color=col, label=lab)
            ax.set_xticks(x, labels, fontsize=6)
            ax.set_yscale("log")
            ax.set_ylabel("ms (mean of 10 reps)")
            ax.legend(fontsize=7)
            _fig(out, "C2_codec")


def _c_tables(out, rows):
    pols = [p for p in C.C_POLICIES if any(r["policy"] == p for r in rows)]
    by = defaultdict(dict)
    for r in rows:
        by[r["id"]][r["policy"]] = r
    ids = sorted(i for i in by if all(p in by[i] for p in pols))
    ref_ok = {i: by[i]["fp16_full"]["correct"] for i in ids}
    main = []
    for p in pols:
        rs = [by[i][p] for i in ids]
        cond = [by[i][p]["correct"] for i in ids if ref_ok[i]]
        rec = {"policy": p, "n": len(rs), "accuracy": np.mean([r["correct"] for r in rs]),
               "acc_given_fp16_correct": np.mean(cond) if cond else None, "n_fp16_correct": len(cond),
               "answer_nll": np.mean([r["answer_nll_mean"] for r in rs]),
               "kl_first_token": np.mean([r["kl_first_token"] for r in rs]),
               "kl_teacher_forced": np.mean([r["kl_teacher_forced_mean"] for r in rs]),
               "evidence_retained": np.mean([r["evidence_retained_frac"] for r in rs]) if
               "evidence_retained_frac" in rs[0] else None,
               "code_tokens_retained": np.mean([r["code_tokens_retained_frac"] for r in rs]) if
               "code_tokens_retained_frac" in rs[0] else None,
               "context_bytes_mean": np.mean([r["bytes"]["context_compressed"] for r in rs]),
               "budget_bytes_mean": np.mean([r["bytes"]["budget"] for r in rs]),
               "max_bytes_over_budget": max(r["bytes"]["context_compressed"] - r["bytes"]["budget"] for r in rs),
               "frac_of_fp16_mean": np.mean([r["bytes"]["frac_of_fp16"] for r in rs]),
               "frac_of_fp16_min": min(r["bytes"]["frac_of_fp16"] for r in rs),
               "frac_of_fp16_max": max(r["bytes"]["frac_of_fp16"] for r in rs),
               "total_live_end_bytes_mean": np.mean([r["bytes"]["total_live_end"] for r in rs]),
               "recon_err_k": np.mean([r["recon_rel_err_k"] for r in rs]) if "recon_rel_err_k" in rs[0] else None,
               "recon_err_v": np.mean([r["recon_rel_err_v"] for r in rs]) if "recon_rel_err_v" in rs[0] else None}
        main.append(rec)
    write_table(out, "partC_main", main, list(main[0].keys()),
                f"Matched INT4-budget comparison on {len(ids)} prompts (Qwen2.5-1.5B-Instruct, greedy)",
                "budget = measured INT4 channel-K/token-V bytes of the pre-question context; frac_of_fp16 = "
                "compressed context bytes / FP16 context bytes; evidence retained = FP16-kept fraction of gold "
                "evidence tokens (eviction) or FP16-selected fraction (hybrid); KL = KL(FP16 || policy)")
    # FP16 reference per cell, and breakdowns
    cell_rows = []
    for n in (2048, 4096):
        for pos in ("start", "middle", "end"):
            for d in (0, 2, 8):
                sel = [i for i in ids if by[i]["fp16_full"]["target_tokens"] == n and
                       by[i]["fp16_full"]["position"] == pos and by[i]["fp16_full"]["distractors"] == d]
                if not sel:
                    continue
                rec = {"target_tokens": n, "position": pos, "distractors": d, "n": len(sel),
                       "context_tokens_mean": np.mean([by[i]["fp16_full"]["n_context"] for i in sel])}
                for p in pols:
                    rec[p] = np.mean([by[i][p]["correct"] for i in sel])
                cell_rows.append(rec)
    write_table(out, "partC_by_cell", cell_rows, list(cell_rows[0].keys()),
                "Accuracy per prompt cell (10 prompts each: descriptive only, not separately powered)")
    br = []
    for fac, vals in (("target_tokens", (2048, 4096)), ("position", ("start", "middle", "end")),
                      ("distractors", (0, 2, 8))):
        for v in vals:
            sel = [i for i in ids if by[i]["fp16_full"][fac] == v]
            for metric in ("correct", "answer_nll_mean", "kl_first_token", "evidence_retained_frac"):
                rec = {"factor": fac, "level": v, "metric": metric, "n": len(sel)}
                for p in pols:
                    xs = [by[i][p].get(metric) for i in sel if by[i][p].get(metric) is not None]
                    rec[p] = float(np.mean(xs)) if xs else None
                br.append(rec)
    write_table(out, "partC_breakdown", br, ["factor", "level", "metric", "n"] + pols,
                "Breakdown by context length, evidence position and distractor count (means)")
    pairs = [("evict_question", "evict_sink_recent"), ("int4_kivi", "int4_tokenwise"),
             ("hybrid_int2", "evict_question"), ("hybrid_int2", "int4_kivi"), ("int4_kivi", "evict_question")] + \
        [(p, "fp16_full") for p in pols if p != "fp16_full"]
    bs = []
    for a, b in pairs:
        if a not in pols or b not in pols:
            continue
        for metric, scale in (("correct", 100.0), ("answer_nll_mean", 1.0)):
            d = [float(by[i][a][metric]) - float(by[i][b][metric]) for i in ids]
            m, lo, hi = paired_bootstrap(d)
            bs.append({"comparison": f"{a} - {b}", "metric": "accuracy (pp)" if metric == "correct" else "answer NLL",
                       "diff": scale * m, "ci95_lo": scale * lo, "ci95_hi": scale * hi, "n_prompts": len(ids)})
    write_table(out, "partC_bootstrap", bs, ["comparison", "metric", "diff", "ci95_lo", "ci95_hi", "n_prompts"],
                f"Paired bootstrap over prompts ({C.BOOTSTRAP_RESAMPLES} resamples)")
    sysr = []
    for p in pols:
        for n in (2048, 4096):
            rs = [by[i][p] for i in ids if by[i][p]["target_tokens"] == n]
            if not rs:
                continue
            t = lambda k: float(np.mean([r["timing_ms"][k] for r in rs]))  # noqa: E731
            sysr.append({"policy": p, "target_tokens": n, "n": len(rs), "prefill_shared_ms": t("prefill_shared"),
                         "score_ms": t("score"), "compress_ms": t("compress"), "suffix_ms": t("suffix"),
                         "decode_ms_per_token": t("decode_per_token"),
                         "packed_context_bytes": np.mean([r["bytes"]["context_compressed"] for r in rs]),
                         "working_cache_tensor_bytes_end": np.mean([r["bytes"]["working_cache_tensor_bytes_end"]
                                                                    for r in rs]),
                         "peak_allocated_MiB": np.mean([r["memory_MiB"]["peak_allocated"] or 0 for r in rs]),
                         "prefill_peak_allocated_MiB": np.mean([r["memory_MiB"]["prefill_peak_allocated"] or 0
                                                                for r in rs])})
    write_table(out, "partC_systems", sysr, list(sysr[0].keys()),
                "Systems cost per policy (means over prompts; times in ms, synchronized)",
                "packed_context_bytes = serialized size; working_cache_tensor_bytes_end = FP16 tensors actually held "
                "on the GPU (quantised entries are dequantised before ordinary SDPA, so they do not shrink); "
                "prefill peak is shared - eviction after prefill cannot reduce it")
    # figure: accuracy breakdown
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (fac, vals) in zip(axes, (("target_tokens", (2048, 4096)), ("position", ("start", "middle", "end")),
                                      ("distractors", (0, 2, 8)))):
        x = np.arange(len(vals))
        w = 0.8 / len(pols)
        for j, p in enumerate(pols):
            a = [np.mean([by[i][p]["correct"] for i in ids if by[i]["fp16_full"][fac] == v]) for v in vals]
            ax.bar(x + (j - len(pols) / 2 + 0.5) * w, a, w, color=POLICY_COLOR[p], label=p)
        ax.set_xticks(x, [str(v) for v in vals])
        ax.set_xlabel(fac)
        ax.set_title(f"exact-match accuracy by {fac} (n per bar = {len(ids) // len(vals)})", fontsize=9)
    axes[0].set_ylabel("accuracy")
    axes[2].legend(fontsize=7)
    _fig(out, "C1_accuracy_breakdown")
    _c_qualitative(out, by)


def _c_outlier(out):
    d = _j(out / "partC" / "kv_outlier_diagnostic.json")
    if not d or not d["prompts"]:
        return
    P = d["prompts"]
    n_layers = len(P[0]["layers"])
    stat = lambda kv, key, li: float(np.mean([p["layers"][li][kv][key] for p in P]))  # noqa: E731
    keys = [("k", "top_over_median_channel_max_abs", "K top/median channel max-abs"),
            ("k", "top_over_median_channel_mean_abs", "K top/median channel mean-abs"),
            ("v", "top_over_median_channel_max_abs", "V top/median channel max-abs"),
            ("v", "top_over_median_channel_mean_abs", "V top/median channel mean-abs"),
            ("k", "rel_err_tokenwise", "K INT4 err token-wise"), ("k", "rel_err_channelwise", "K INT4 err channel-wise"),
            ("v", "rel_err_tokenwise", "V INT4 err token-wise"), ("v", "rel_err_channelwise", "V INT4 err channel-wise"),
            ("k", "group_max_over_median_tokenwise", "K group max/median token-wise"),
            ("k", "group_max_over_median_channelwise", "K group max/median channel-wise")]
    rr = []
    for li in list(range(n_layers)) + ["all"]:
        lis = range(n_layers) if li == "all" else [li]
        r = {"layer": li}
        for kv, key, lab in keys:
            r[lab] = float(np.mean([stat(kv, key, j) for j in lis]))
        r["K top channel (mode over prompts)"] = "" if li == "all" else             int(np.bincount([p["layers"][li]["k"]["top_channel"] for p in P]).argmax())
        rr.append(r)
    write_table(out, "partC_kv_outlier", rr, list(rr[0].keys()),
                f"DIAGNOSTIC - K/V channel outliers and INT{d['bits']} reconstruction error by grouping "
                f"({len(P)} prompts, mean over prompts)",
                f"rule: {d['rule']}; {d['cache']}; rel_err = {d['rel_err']}; tunes nothing")
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    x = np.arange(n_layers)
    for kv, col, lab in (("k", RED, "K"), ("v", BLUE, "V")):
        axes[0].plot(x, [stat(kv, "top_over_median_channel_max_abs", i) for i in x], "-o", ms=3, color=col,
                     label=f"{lab}: max|.|")
        axes[0].plot(x, [stat(kv, "top_over_median_channel_mean_abs", i) for i in x], "--", color=col,
                     label=f"{lab}: mean|.|")
        axes[1].plot(x, [stat(kv, "rel_err_tokenwise", i) for i in x], "-o", ms=3, color=col, label=f"{lab} token-wise")
        axes[1].plot(x, [stat(kv, "rel_err_channelwise", i) for i in x], "--s", ms=3, color=col,
                     label=f"{lab} channel-wise")
    axes[0].set_yscale("log")
    axes[0].set_title("top channel / median channel", fontsize=9)
    axes[1].set_title(f"INT{d['bits']} relative reconstruction error", fontsize=9)
    for ax in axes[:2]:
        ax.set_xlabel("layer")
        ax.legend(fontsize=7)
    li = int(np.argmax([stat("k", "top_over_median_channel_max_abs", i) for i in x]))
    mk = np.max([p["layers"][li]["k"]["max_abs_per_channel"] for p in P], axis=0)
    mv = np.max([p["layers"][li]["v"]["max_abs_per_channel"] for p in P], axis=0)
    axes[2].bar(np.arange(len(mk)), mk, color=RED, width=1.0, label="max|K|")
    axes[2].bar(np.arange(len(mv)), mv, color=BLUE, width=1.0, alpha=0.6, label="max|V|")
    axes[2].set_title(f"layer {li}: per-channel max over tokens and prompts", fontsize=9)
    axes[2].set_xlabel("channel (kv head x head_dim)")
    axes[2].legend(fontsize=7)
    fig.suptitle("DIAGNOSTIC (fixed 18-prompt subset; FP16 context cache)", fontsize=9)
    plt.tight_layout()
    _fig(out, "C4_kv_outlier_diagnostic")


def _c_qualitative(out, by):
    pc = out / "partC"
    sels = defaultdict(dict)
    for s in _jl(pc / "selections.jsonl"):
        sels[s["id"]][s["policy"]] = s
    scores = {s["id"]: s["scores_pooled"] for s in _jl(pc / "scores.jsonl")}
    prompts = {p["id"]: p for p in _jl(pc / "prompts.jsonl.gz")}
    ids = [i for i in C.C_QUALITATIVE if i in by and i in prompts]
    if not ids:
        return
    lines = ["### Fixed qualitative cases (rule: case 00 of each length x position cell at 8 distractors)\n"]
    for i in ids:
        e = prompts[i]
        lines.append(f"**{i}** - gold code `{e['code']}`, context {e['n_context']} tokens, evidence tokens "
                     f"{min(e['evidence_tokens'])}-{max(e['evidence_tokens'])}\n")
        lines.append("| policy | output | correct | evidence kept/FP16 | answer NLL | KL first token |")
        lines.append("|---|---|---|---|---|---|")
        for p, r in by[i].items():
            lines.append(f"| {p} | `{r['generated_text'][:40]!r}` | {r['correct']} | "
                         f"{_fmt(r.get('evidence_retained_frac'))} | {_fmt(r['answer_nll_mean'])} | "
                         f"{_fmt(r['kl_first_token'])} |")
        lines.append("")
    (out / "tables" / "partC_qualitative.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(len(ids), 1, figsize=(12, 1.9 * len(ids)), squeeze=False)
    for ax, i in zip(axes[:, 0], ids):
        e = prompts[i]
        L = e["n_context"]
        rows = [("evict_sink_recent", "kept"), ("evict_question", "kept"), ("hybrid_int2", "selected_fp16")]
        for y, (p, key) in enumerate(rows):
            m = np.zeros(L)
            s = sels.get(i, {}).get(p)
            if s and s.get(key):
                m[s[key]] = 1
            ax.imshow(m[None], extent=(0, L, y, y + 0.8), aspect="auto", cmap="Greys", vmin=0, vmax=1)
        ev = e["evidence_tokens"]
        ax.axvspan(min(ev), max(ev) + 1, color=RED, alpha=0.35)
        if i in scores:
            sc = np.array(scores[i])
            ax.plot(np.arange(L), 3 + 0.9 * sc / max(sc.max(), 1e-12), color=BLUE, lw=0.6)
        ax.set_ylim(0, 4)
        ax.set_yticks([0.4, 1.4, 2.4, 3.4], ["sink+recent kept", "question kept", "hybrid FP16", "question score"],
                      fontsize=6)
        ax.set_xlim(0, L)
        ax.set_title(f"{i} (red = gold evidence span)", fontsize=8)
    axes[-1, 0].set_xlabel("context token position")
    plt.tight_layout()
    _fig(out, "C3_selection_masks")


# ============================================================================ main
def analyze(out):
    out = Path(out)
    for fn in (part_a, part_b, part_c):
        try:
            fn(out)
        except Exception as e:   # noqa: BLE001 - one broken part must not hide the others
            import traceback
            traceback.print_exc()
            print(f"analysis {fn.__name__} failed: {e}", flush=True)
            raise
    print(f"analysis written to {out / 'tables'} and {out / 'figures'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/task2")
    analyze(ap.parse_args().out)
