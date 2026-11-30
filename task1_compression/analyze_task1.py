"""Tables, paired bootstrap intervals, figures and qualitative cases for Task 1.

    python -m task1_compression.analyze_task1 --out results/task1

Reads only the saved per-condition files, so it can be re-run without a GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from . import config as C

# reference categorical palette, fixed order (blue, orange, aqua, violet) + neutral gray
BLUE, ORANGE, AQUA, VIOLET, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#8a8a8a", "#191919", "#666666"
METHOD_COLOR = {"P1 magnitude": BLUE, "P2 Wanda": ORANGE, "P3 non-uniform Wanda": AQUA,
                "Q1 RTN": BLUE, "Q2 AWQ-style": ORANGE, "Q3 mixed precision": AQUA}

PRUNE_NAMES = [f"p1_mag_s{s}" for s in (25, 50, 75)] + [f"p2_wanda_s{s}" for s in (25, 50, 75)] + \
              ["p3_s50", "p3_s75", "p2_wanda_2of4"]
QUANT_NAMES = [f"q1_rtn_int{b}" for b in (8, 4, 3)] + [f"q2_awq_int{b}" for b in (8, 4, 3)] + \
              ["q3_int4budget", "q3_int3budget", "q2_awq_int2_probe"]
ALL_NAMES = ["fp16"] + PRUNE_NAMES + QUANT_NAMES
PAIRS = [  # (candidate, reference, HellaSwag set) for paired bootstrap intervals
    ("p3_s50", "p2_wanda_s50"), ("p3_s75", "p2_wanda_s75"),
    ("q3_int4budget", "q2_awq_int4"), ("q3_int3budget", "q2_awq_int3"),
    ("p2_wanda_s50", "p1_mag_s50"), ("p2_wanda_s75", "p1_mag_s75"), ("p2_wanda_2of4", "p2_wanda_s50"),
    ("q2_awq_int4", "q1_rtn_int4"), ("q2_awq_int3", "q1_rtn_int3"),
]


# ----------------------------------------------------------------------------- loading
def _jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load(out):
    conds = {}
    for n in ALL_NAMES:
        d = out / "conditions" / n
        if not (d / "summary.json").exists():
            continue
        conds[n] = {"summary": json.loads((d / "summary.json").read_text()),
                    "wiki": _jl(d / "wikitext2_windows.jsonl"), "c4": _jl(d / "c4_validation_windows.jsonl"),
                    "hs": _jl(d / "hellaswag_examples.jsonl"),
                    "records": json.loads((d / "compress_records.json").read_text())
                    if (d / "compress_records.json").exists() else None}
    return conds


# ----------------------------------------------------------------------------- bootstrap
def paired_bootstrap(a, b, field, B=C.BOOTSTRAP_RESAMPLES, seed=C.SEED):
    rng = np.random.default_rng(seed)
    if field in ("wiki", "c4"):
        na, nb = np.array([w["nll_sum"] for w in a]), np.array([w["nll_sum"] for w in b])
        n = np.array([w["n"] for w in a])
        assert np.array_equal(n, np.array([w["n"] for w in b]))
        idx = rng.integers(0, len(n), (B, len(n)))
        tok = n[idx].sum(1)
        pa, pb = np.exp(na[idx].sum(1) / tok), np.exp(nb[idx].sum(1) / tok)
        dn = (na[idx].sum(1) - nb[idx].sum(1)) / tok
        point_p = math.exp(na.sum() / n.sum()) - math.exp(nb.sum() / n.sum())
        point_n = (na.sum() - nb.sum()) / n.sum()
        return {"metric": f"{field} PPL difference (cand - ref)", "point": point_p,
                "ci95": np.percentile(pa - pb, [2.5, 97.5]).tolist(),
                "nll_point": point_n, "nll_ci95": np.percentile(dn, [2.5, 97.5]).tolist(), "n_units": int(len(n))}
    k = min(len(a), len(b))
    assert [e["order"] for e in a[:k]] == [e["order"] for e in b[:k]]
    out = {}
    for key in ("correct", "correct_norm"):
        x = np.array([e[key] for e in a[:k]], float) - np.array([e[key] for e in b[:k]], float)
        idx = rng.integers(0, k, (B, k))
        bs = x[idx].mean(1)
        out[key] = {"point_pp": 100 * x.mean(), "ci95_pp": (100 * np.percentile(bs, [2.5, 97.5])).tolist()}
    return {"metric": "HellaSwag accuracy difference, percentage points (cand - ref)", "n_examples": k, **out}


# ----------------------------------------------------------------------------- tables
def _fmt(x, d=3):
    return "" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def summary_rows(conds):
    base = conds.get("fp16")
    rows = []
    for n, c in conds.items():
        s = c["summary"]
        st = s["storage"]
        r = {"condition": n,
             "wiki_ppl": s["wikitext2"]["ppl"], "wiki_nll": s["wikitext2"]["mean_nll"],
             "wiki_N": s["wikitext2"]["N_scored_tokens"],
             "c4_ppl": s["c4_validation"]["ppl"], "c4_nll": s["c4_validation"]["mean_nll"],
             "c4_N": s["c4_validation"]["N_scored_tokens"],
             "hs_n": s["hellaswag"]["n_examples"], "hs_acc": s["hellaswag"]["acc"],
             "hs_acc_norm": s["hellaswag"]["acc_norm"],
             "hs512_acc": s["hellaswag"]["diag512_acc"], "hs512_acc_norm": s["hellaswag"]["diag512_acc_norm"],
             "calib_nll": s["calibration_c4_nll"], "dev_nll": s["development_c4_nll"],
             "eligible_sparsity": 1 - s["eligible_nonzero_fraction"],
             "storage_kind": st["kind"], "total_MB": st["total_bytes"] / 1e6,
             "nominal_bits": st.get("nominal_bits_per_eligible_weight"),
             "effective_bits_incl_meta": st.get("effective_bits_per_eligible_weight")}
        if base:
            b = base["summary"]
            r["d_wiki_ppl"] = r["wiki_ppl"] - b["wikitext2"]["ppl"]
            r["d_c4_ppl"] = r["c4_ppl"] - b["c4_validation"]["ppl"]
            k = r["hs_n"]
            bh = base["hs"][:k]
            r["d_hs_acc_norm_pp_paired"] = 100 * (np.mean([e["correct_norm"] for e in c["hs"][:k]])
                                                  - np.mean([e["correct_norm"] for e in bh]))
            r["d_hs_acc_pp_paired"] = 100 * (np.mean([e["correct"] for e in c["hs"][:k]])
                                             - np.mean([e["correct"] for e in bh]))
            r["size_vs_fp16"] = st["total_bytes"] / b["storage"]["total_bytes"]
        rows.append(r)
    return rows


def resource_rows(conds):
    rows = []
    base = conds.get("fp16", {}).get("summary")
    for n, c in conds.items():
        s = c["summary"]
        st, lat, comp = s["storage"], s.get("latency", {}), s.get("compression", {})
        r = {"condition": n, "packed_or_sparse_MB": st["total_bytes"] / 1e6,
             "dense_fp16_MB_as_executed": (base["storage"]["total_bytes"] / 1e6) if base else None,
             "nm24_estimate_MB": (st.get("nm24_compressed_estimate_total_bytes") or 0) / 1e6 or None,
             "weight_memory_MiB_allocated": s["weight_memory_MiB"],
             "eval_peak_allocated_MiB": s.get("eval_peak_allocated_MiB"),
             "compress_total_s": comp.get("total_time_s"), "compress_stats_s": comp.get("stats_time_s"),
             "compress_apply_s": comp.get("compress_time_s"), "compress_peak_MiB": comp.get("peak_allocated_MiB")}
        for k in ("prefill_512", "prefill_2048"):
            if k in lat:
                r[f"{k}_ms"] = lat[k]["mean_ms"]
                r[f"{k}_ms_std"] = lat[k]["std_ms"]
        if "decode_64" in lat:
            r["decode64_ms_per_token"] = lat["decode_64"]["ms_per_token"]
            r["decode64_peak_MiB"] = lat["decode_64"].get("peak_allocated_MiB")
        if base and "latency" in base and "prefill_512" in lat:
            r["theoretical_storage_ratio"] = st["total_bytes"] / base["storage"]["total_bytes"]
            r["measured_prefill512_ratio"] = lat["prefill_512"]["mean_ms"] / base["latency"]["prefill_512"]["mean_ms"]
            r["measured_decode_ratio"] = lat["decode_64"]["mean_ms"] / base["latency"]["decode_64"]["mean_ms"]
        rows.append(r)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def write_md(path, rows, cols, title):
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- figures
def _int_x(fig):
    for ax in fig.axes:
        if ax.get_xlabel() == "block index":
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})


def _log_ppl_axis(ax):
    """Log y axis with plain decade labels (10, 100, 1k, ..., 1M). ScalarFormatter switches to an offset ("1e6")
    on wide ranges, which turns the decade ticks into 0.00 ... 1.00."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def fig_pruning(conds, fig_dir, plt):
    fam = {"P1 magnitude": "p1_mag_s{}", "P2 Wanda": "p2_wanda_s{}"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, (key, lab) in zip(axes, (("wikitext2", "WikiText-2 PPL (log)"), ("c4_validation", "C4 val PPL (log)"),
                                     ("hs", "HellaSwag acc_norm, first 512 (%)"))):
        def val(n):
            s = conds[n]["summary"]
            return 100 * s["hellaswag"]["diag512_acc_norm"] if key == "hs" else s[key]["ppl"]
        for name, pat in fam.items():
            xs = [s for s in (25, 50, 75) if pat.format(s) in conds]
            ax.plot(xs, [val(pat.format(s)) for s in xs], "-o", color=METHOD_COLOR[name], lw=2, ms=5, label=name)
        p3 = [s for s in (50, 75) if f"p3_s{s}" in conds]
        if p3:
            ax.plot(p3, [val(f"p3_s{s}") for s in p3], "-D", color=AQUA, lw=2, ms=5, label="P3 non-uniform Wanda")
        if "p2_wanda_2of4" in conds:
            ax.plot([50], [val("p2_wanda_2of4")], "s", color=VIOLET, ms=7, label="Wanda 2:4")
        if "fp16" in conds:
            ax.axhline(val("fp16"), color=GRAY, ls="--", lw=1, label="FP16")
        if key != "hs":
            _log_ppl_axis(ax)
        ax.set_xlabel("eligible-weight sparsity (%)")
        ax.set_title(lab, fontsize=9, color=INK)
        ax.set_xticks([25, 50, 75])
    axes[0].legend(fontsize=7.5, loc="upper left")
    _int_x(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_pruning_quality_vs_sparsity.png")
    plt.close(fig)


def fig_quant(conds, fig_dir, plt):
    fam = {"Q1 RTN": ["q1_rtn_int8", "q1_rtn_int4", "q1_rtn_int3"],
           "Q2 AWQ-style": ["q2_awq_int8", "q2_awq_int4", "q2_awq_int3"],
           "Q3 mixed precision": ["q3_int4budget", "q3_int3budget"]}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, (key, lab) in zip(axes, (("wikitext2", "WikiText-2 PPL (log)"), ("c4_validation", "C4 val PPL (log)"),
                                     ("hs", "HellaSwag acc_norm, first 512 (%)"))):
        def val(n):
            s = conds[n]["summary"]
            return 100 * s["hellaswag"]["diag512_acc_norm"] if key == "hs" else s[key]["ppl"]
        for name, ns in fam.items():
            ns = [n for n in ns if n in conds]
            if not ns:
                continue
            xs = [conds[n]["summary"]["storage"]["total_bytes"] / 1e6 for n in ns]
            ax.plot(xs, [val(n) for n in ns], "-o" if name != "Q3 mixed precision" else "D",
                    color=METHOD_COLOR[name], lw=2, ms=5, label=name)
        if "q2_awq_int2_probe" in conds and key != "hs":
            n = "q2_awq_int2_probe"
            ax.plot([conds[n]["summary"]["storage"]["total_bytes"] / 1e6], [val(n)], "x", color=GRAY, ms=7,
                    label="AWQ INT2 (probe)")
        if "fp16" in conds:
            ax.axhline(val("fp16"), color=GRAY, ls="--", lw=1, label="FP16")
        if key != "hs":
            _log_ppl_axis(ax)
        ax.set_xlabel("packed model size (MB, all metadata incl.)")
        ax.set_title(lab, fontsize=9, color=INK)
    axes[0].legend(fontsize=7.5)
    _int_x(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_quant_quality_vs_bytes.png")
    plt.close(fig)


def fig_p3(out, conds, fig_dir, plt):
    p = out / "selection" / "p3_selection.json"
    if not p.exists():
        return
    sel = json.loads(p.read_text())
    dense = json.loads((out / "sensitivity" / "dense_analysis.json").read_text())["layers"]
    probe = json.loads((out / "sensitivity" / "p3_block_dnll.json").read_text())["dnll"]
    targets = sorted({r["target"] for r in sel["runs"]})
    fig, axes = plt.subplots(len(targets), 3, figsize=(11, 3 * len(targets)), squeeze=False)
    for i, s in enumerate(targets):
        L = len(dense)
        owl = np.array([d["owl_outlier_ratio"][str(C.OWL_M)] for d in dense])
        fis = np.array([sum(d["proj"][p]["per_sparsity"][str(s)]["wanda_fisher_err"] for p in C.ELIGIBLE) for d in dense])
        dn = np.array(probe[str(s)])

        def mm(v, lg):
            v = np.log(np.maximum(v, 1e-30)) if lg else v
            return (v - v.min()) / (v.max() - v.min() + 1e-30)
        ax = axes[i, 0]
        for v, lab, col, lg in ((owl, f"OWL outlier ratio (M={C.OWL_M:g})", BLUE, False),
                                (fis, "Fisher-weighted Wanda error (log)", ORANGE, True),
                                (dn, "isolated block ΔNLL" + (" (log)" if dn.min() > 0 else ""), AQUA, dn.min() > 0)):
            ax.plot(range(L), mm(v, lg), "-o", color=col, lw=2, ms=3, label=lab)
        ax.set_title(f"block sensitivity, min-max normalised (target {int(100 * s)}%)", fontsize=9)
        ax.set_xlabel("block index")
        ax.legend(fontsize=7)
        ax = axes[i, 1]
        ch = sel["chosen"][str(s)]
        run = next(r for r in sel["runs"] if r["target"] == s and r["sensitivity"] == ch["sensitivity"]
                   and r["lambda"] == ch["lambda"])
        ax.bar(range(L), [100 * x for x in run["block_sparsity"]], color=AQUA, width=0.8)
        ax.axhline(100 * s, color=GRAY, ls="--", lw=1)
        ax.set_ylim(0, 90)
        ax.set_title(f"chosen allocation: {ch['sensitivity']}, λ={ch['lambda']}", fontsize=9)
        ax.set_xlabel("block index")
        ax.set_ylabel("block sparsity (%)")
        ax = axes[i, 2]
        uni = ch["uniform_dev_nll"]
        for j, (sens, col) in enumerate(zip(C.P3_SENSITIVITIES, (BLUE, ORANGE, AQUA))):
            rs = sorted([r for r in sel["runs"] if r["target"] == s and r["sensitivity"] == sens], key=lambda r: r["lambda"])
            ax.plot([r["lambda"] for r in rs], [r["dev_nll"] - uni for r in rs], "-o", color=col, lw=2, ms=4, label=sens)
        ax.axhline(0, color=GRAY, ls="--", lw=1, label="uniform (P2)")
        ax.set_xlabel("λ (allocation spread)")
        ax.set_ylabel("dev NLL − uniform dev NLL")
        ax.set_title("development-split selection grid", fontsize=9)
        ax.legend(fontsize=7)
    _int_x(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_p3_sensitivity_allocation.png")
    plt.close(fig)


def fig_q3(out, conds, fig_dir, plt):
    if "q2_awq_int3" not in conds:
        return
    recs = conds["q2_awq_int3"]["records"]
    L = len(recs)
    M = np.array([[recs[l]["proj"][p]["fisher_err"] for p in C.ELIGIBLE] for l in range(L)])
    R = np.array([[recs[l]["proj"][p]["rel_out_err"] for p in C.ELIGIBLE] for l in range(L)])
    panels = [("log10 Fisher-weighted error, uniform AWQ INT3", np.log10(np.maximum(M, 1e-30)), "Blues"),
              ("log10 relative output error, uniform AWQ INT3", np.log10(np.maximum(R, 1e-30)), "Blues")]
    for n in ("q3_int4budget", "q3_int3budget"):
        if n in conds:
            bm = conds[n]["summary"]["compression"]["bits_map"]
            panels.append((f"{n}: assigned bits ({conds[n]['summary']['compression']['sensitivity']})",
                           np.array([[bm[f"{l}:{p}"] for p in C.ELIGIBLE] for l in range(L)]), "Blues"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 5.2))
    for ax, (title, A, cmap) in zip(np.atleast_1d(axes), panels):
        bits = "bits" in title
        im = ax.imshow(A, aspect="auto", cmap=cmap, vmin=(1 if bits else None), vmax=(8 if bits else None))
        ax.set_xticks(range(7))
        ax.set_xticklabels([p.replace("_proj", "") for p in C.ELIGIBLE], rotation=45)
        ax.set_ylabel("block index")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(title, fontsize=8)
        ax.grid(False)
        if bits:
            for l in range(A.shape[0]):
                for j in range(A.shape[1]):
                    ax.text(j, l, int(A[l, j]), ha="center", va="center", fontsize=5.5,
                            color="white" if A[l, j] >= 6 else INK)
        fig.colorbar(im, ax=ax, fraction=0.05)
    _int_x(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_q3_sensitivity_bitmap.png")
    plt.close(fig)


def fig_rq1(out, fig_dir, plt):
    p = out / "sensitivity" / "dense_analysis.json"
    if not p.exists():
        return
    dense = json.loads(p.read_text())["layers"]
    L = len(dense)
    cols = (BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", VIOLET)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    for j, proj in enumerate(C.ELIGIBLE):
        jac = [dense[l]["proj"][proj]["per_sparsity"]["0.5"]["jaccard_mag_wanda"] for l in range(L)]
        axes[0].plot(range(L), jac, "-", color=cols[j], lw=1.6, label=proj.replace("_proj", ""))
        ratio = [dense[l]["proj"][proj]["per_sparsity"]["0.5"]["magnitude_rel_out_err"] /
                 max(dense[l]["proj"][proj]["per_sparsity"]["0.5"]["wanda_rel_out_err"], 1e-30) for l in range(L)]
        axes[1].plot(range(L), ratio, "-", color=cols[j], lw=1.6)
        axes[3].plot(range(L), [dense[l]["proj"][proj]["act_norm_max_over_median"] for l in range(L)], "-",
                     color=cols[j], lw=1.6)
    axes[0].set_title("pruned-set Jaccard, magnitude vs Wanda (50%)", fontsize=8.5)
    axes[1].set_title("isolated output error ratio, magnitude / Wanda (50%)", fontsize=8.5)
    axes[1].set_yscale("log")
    axes[3].set_title("input-feature norm: max / median", fontsize=8.5)
    axes[3].set_yscale("log")
    for k, s in enumerate(C.SPARSITIES):
        jac = [np.mean([dense[l]["proj"][p]["per_sparsity"][str(s)]["jaccard_mag_wanda"] for p in C.ELIGIBLE])
               for l in range(L)]
        axes[2].plot(range(L), jac, "-o", color=(BLUE, ORANGE, AQUA)[k], lw=1.6, ms=3, label=f"{int(100 * s)}%")
    axes[2].set_title("mean Jaccard over projections, by sparsity", fontsize=8.5)
    axes[2].legend(fontsize=7)
    axes[0].legend(fontsize=6.5, ncol=2)
    for ax in axes:
        ax.set_xlabel("block index")
    _int_x(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_rq1_magnitude_vs_activation.png")
    plt.close(fig)


def fig_layer_errors(conds, fig_dir, plt):
    pairs = [("p1_mag_s50", "p2_wanda_s50", "pruning 50%"), ("q1_rtn_int3", "q2_awq_int3", "quantization INT3")]
    pairs = [p for p in pairs if p[0] in conds and p[1] in conds]
    if not pairs:
        return
    fig, axes = plt.subplots(1, 2 * len(pairs), figsize=(5.5 * len(pairs), 3.1), squeeze=False)
    axes = axes[0]
    for i, (a, b, lab) in enumerate(pairs):
        for n, col, nm in ((a, BLUE, a), (b, ORANGE, b)):
            recs = conds[n]["records"]
            axes[2 * i].plot([r["layer"] for r in recs], [r["block_rel_err"] for r in recs], "-o", color=col,
                             lw=1.6, ms=3, label=nm)
            per = [np.mean([r["proj"][p]["rel_out_err"] for r in recs]) for p in C.ELIGIBLE]
            off = -0.2 if col == BLUE else 0.2
            axes[2 * i + 1].bar(np.arange(7) + off, per, width=0.38, color=col, label=nm)
        axes[2 * i].set_yscale("log")
        axes[2 * i].set_xlabel("block index")
        axes[2 * i].set_title(f"block output error on calibration ({lab})", fontsize=8.5)
        axes[2 * i].legend(fontsize=7)
        axes[2 * i + 1].set_xticks(range(7))
        axes[2 * i + 1].set_xticklabels([p.replace("_proj", "") for p in C.ELIGIBLE], rotation=45)
        axes[2 * i + 1].set_yscale("log")
        axes[2 * i + 1].set_title(f"mean projection relative output error ({lab})", fontsize=8.5)
    _int_x(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_calibration_layer_errors.png")
    plt.close(fig)


def fig_calib_vs_heldout(rows, fig_dir, plt):
    rows = [r for r in rows if r["condition"] != "q2_awq_int2_probe"]
    if len(rows) < 3:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    x = np.array([r["dev_nll"] for r in rows])
    res = {}
    for ax, (k, lab) in zip(axes, (("wiki_nll", "WikiText-2 test NLL"), ("hs512_acc_norm", "HellaSwag acc_norm (first 512)"))):
        y = np.array([r[k] for r in rows])
        cols = [BLUE if r["condition"].startswith("p") else ORANGE if r["condition"].startswith("q") else GRAY for r in rows]
        ax.scatter(x, y, c=cols, s=28, edgecolors="white", linewidths=1)
        for r, xi, yi in zip(rows, x, y):
            if r["condition"] in ("fp16", "p3_s50", "p3_s75", "q3_int3budget", "q3_int4budget"):
                ax.annotate(r["condition"], (xi, yi), fontsize=6.5, color=INK2, xytext=(3, 3), textcoords="offset points")
        rho = _spearman(x, y)
        res[k] = rho
        ax.set_xlabel("C4 development NLL (selection criterion)")
        ax.set_ylabel(lab)
        ax.set_title(f"Spearman ρ = {rho:.3f} (n={len(rows)}); blue=pruning, orange=quant.", fontsize=8)
    _int_x(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_calibration_vs_heldout.png")
    plt.close(fig)
    return res


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


# ----------------------------------------------------------------------------- qualitative
def qualitative(conds, out):
    show = [n for n in ("fp16", "p1_mag_s50", "p2_wanda_s50", "p3_s50", "p2_wanda_2of4", "p2_wanda_s75", "p3_s75",
                        "q1_rtn_int3", "q2_awq_int3", "q3_int3budget", "q2_awq_int4") if n in conds]
    if "fp16" not in conds:
        return
    hs = {n: {e["order"]: e for e in conds[n]["hs"]} for n in show}
    k = C.HS_DIAG
    orders = list(range(k))
    sel = orders[:3]   # rule fixed in advance: first 3 by order ...
    def flips(n):      # ... + first 3 where FP16 is right and the condition is wrong (acc_norm), per condition
        return [o for o in orders if o in hs.get(n, {}) and hs["fp16"][o]["correct_norm"] and not hs[n][o]["correct_norm"]][:3]
    for n in ("p2_wanda_s50", "q2_awq_int3", "p3_s75"):
        sel += [o for o in flips(n) if o not in sel]
    rows = []
    for o in sel:
        for n in show:
            e = hs[n].get(o)
            if e is None:
                continue
            rows.append({"order": o, "condition": n, "gold": e["gold"], "pred_norm": e["pred_norm"],
                         "ll_per_char": [round(e["ll"][i] / e["nchar"][i], 4) for i in range(4)],
                         "ll": [round(v, 3) for v in e["ll"]]})
    (out / "tables" / "qualitative_hellaswag.json").write_text(json.dumps(
        {"selection_rule": "first 3 diagnostic examples by order + first 3 where FP16 is correct (acc_norm) and "
                           "P2-50% / Q2-INT3 / P3-75% respectively is wrong",
         "rows": rows}, indent=1))
    cont = {n: conds[n]["summary"].get("continuations") for n in show}
    lines = ["### Fixed greedy continuations (32 tokens)", ""]
    for i, p in enumerate(C.CONTINUATION_PROMPTS):
        lines.append(f"**Prompt:** `{p}`\n")
        for n in show:
            if cont[n]:
                txt = cont[n][i]["continuation"].replace("\n", " ⏎ ").replace("|", "\\|")
                lines.append(f"- {n}: {txt}")
        lines.append("")
    (out / "tables" / "qualitative_continuations.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- main
def analyze(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    out = Path(out)
    (out / "tables").mkdir(exist_ok=True, parents=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    conds = load(out)
    rows = summary_rows(conds)
    write_csv(out / "tables" / "summary_all_conditions.csv", rows)
    write_md(out / "tables" / "summary_all_conditions.md", rows,
             ["condition", "eligible_sparsity", "total_MB", "effective_bits_incl_meta", "wiki_ppl", "d_wiki_ppl",
              "c4_ppl", "d_c4_ppl", "hs_n", "hs_acc", "hs_acc_norm", "d_hs_acc_norm_pp_paired", "hs512_acc_norm",
              "calib_nll", "dev_nll"], "Task 1 quality summary (paired changes vs FP16)")
    res = resource_rows(conds)
    write_csv(out / "tables" / "resources.csv", res)
    write_md(out / "tables" / "resources.md", res,
             ["condition", "packed_or_sparse_MB", "dense_fp16_MB_as_executed", "weight_memory_MiB_allocated",
              "compress_total_s", "compress_peak_MiB", "prefill_512_ms", "prefill_2048_ms", "decode64_ms_per_token",
              "eval_peak_allocated_MiB", "theoretical_storage_ratio", "measured_prefill512_ratio",
              "measured_decode_ratio"], "Resource accounting (storage is a packed estimate; execution is dense FP16)")
    boots = {}
    for a, b in PAIRS:
        if a in conds and b in conds:
            boots[f"{a} - {b}"] = {"wikitext2": paired_bootstrap(conds[a]["wiki"], conds[b]["wiki"], "wiki"),
                                   "c4_validation": paired_bootstrap(conds[a]["c4"], conds[b]["c4"], "c4"),
                                   "hellaswag": paired_bootstrap(conds[a]["hs"], conds[b]["hs"], "hs")}
    (out / "tables" / "bootstrap_paired_ci.json").write_text(json.dumps(boots, indent=1))
    lines = ["### Paired 95% bootstrap intervals (10,000 resamples; windows for PPL, examples for HellaSwag)", "",
             "| comparison | ΔPPL wiki [95% CI] | ΔPPL C4 [95% CI] | Δacc_norm pp [95% CI] (n) |", "|---|---|---|---|"]
    for k, v in boots.items():
        w, c, h = v["wikitext2"], v["c4_validation"], v["hellaswag"]
        lines.append(f"| {k} | {w['point']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}] | "
                     f"{c['point']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | "
                     f"{h['correct_norm']['point_pp']:+.2f} [{h['correct_norm']['ci95_pp'][0]:+.2f}, "
                     f"{h['correct_norm']['ci95_pp'][1]:+.2f}] ({h['n_examples']}) |")
    (out / "tables" / "bootstrap_paired_ci.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # matched-budget checks
    checks = {}
    for s in (50, 75):
        if f"p3_s{s}" in conds and f"p2_wanda_s{s}" in conds:
            a, b = conds[f"p3_s{s}"]["summary"], conds[f"p2_wanda_s{s}"]["summary"]
            checks[f"p3_s{s} vs p2_wanda_s{s}"] = {"p3_eligible_nonzeros": a["eligible_nonzeros"],
                                                   "p2_eligible_nonzeros": b["eligible_nonzeros"],
                                                   "difference": a["eligible_nonzeros"] - b["eligible_nonzeros"]}
    for tag, ref in (("int4budget", "q2_awq_int4"), ("int3budget", "q2_awq_int3")):
        if f"q3_{tag}" in conds and ref in conds:
            a, b = conds[f"q3_{tag}"]["summary"]["storage"], conds[ref]["summary"]["storage"]
            checks[f"q3_{tag} vs {ref}"] = {"q3_total_bytes": a["total_bytes"], "budget_total_bytes": b["total_bytes"],
                                            "q3_measured_packed_eligible": a.get("eligible_bytes_measured_by_packing"),
                                            "within_budget": a["total_bytes"] <= b["total_bytes"],
                                            "q3_bits_histogram": a["bits_histogram"]}
    (out / "tables" / "matched_budget_checks.json").write_text(json.dumps(checks, indent=1))
    # selection effort and calibration-vs-held-out carry over
    carry = {}
    for f in ("p3_selection.json", "q3_selection.json"):
        p = out / "selection" / f
        if p.exists():
            sel = json.loads(p.read_text())
            carry[f] = {"n_dev_runs": len(sel["runs"]), "total_time_s": sum(r["time_s"] for r in sel["runs"]),
                        "chosen": sel["chosen"]}
    for a, b in PAIRS[:4]:
        if a in conds and b in conds:
            sa, sb = conds[a]["summary"], conds[b]["summary"]
            carry[f"{a} - {b}"] = {"d_calib_nll": sa["calibration_c4_nll"] - sb["calibration_c4_nll"],
                                   "d_dev_nll": sa["development_c4_nll"] - sb["development_c4_nll"],
                                   "d_wiki_nll": sa["wikitext2"]["mean_nll"] - sb["wikitext2"]["mean_nll"],
                                   "d_c4val_nll": sa["c4_validation"]["mean_nll"] - sb["c4_validation"]["mean_nll"],
                                   "d_hs_acc_norm": sa["hellaswag"]["acc_norm"] - sb["hellaswag"]["acc_norm"]}
    figs = {}
    for fn in (lambda: fig_pruning(conds, fig_dir, plt), lambda: fig_quant(conds, fig_dir, plt),
               lambda: fig_p3(out, conds, fig_dir, plt), lambda: fig_q3(out, conds, fig_dir, plt),
               lambda: fig_rq1(out, fig_dir, plt), lambda: fig_layer_errors(conds, fig_dir, plt)):
        fn()
    figs["spearman_dev_vs_heldout"] = fig_calib_vs_heldout(rows, fig_dir, plt)
    carry["spearman_across_conditions"] = figs["spearman_dev_vs_heldout"]
    (out / "tables" / "calibration_carryover.json").write_text(json.dumps(carry, indent=1))
    qualitative(conds, out)
    print(f"analysis written to {out / 'tables'} and {fig_dir} ({len(conds)} conditions)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/task1")
    analyze(Path(ap.parse_args().out))
