"""Regenerate every report figure from results/ as vector PDF (report/figures/).

All legends are placed outside the plotting area (below the panels), so no data are hidden.

    python report/make_figures.py
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

# validated categorical order (dataviz reference palette, light mode)
C1, C2, C3, C4, C5, C6, C7, C8 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
W = 5.5  # NeurIPS text width, inches
BITS_CMAP = ListedColormap(["#e34948", "#eda100", "#8fc1f0", "#2a78d6"])
PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.3, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 3.5, "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.columnspacing": 1.0, "legend.handletextpad": 0.4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "axes.titleweight": "normal",
    "axes.titlelocation": "center",
})


def rcsv(p):
    with open(RES / p, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def rjson(p):
    return json.loads((RES / p).read_text(encoding="utf8"))


def rjsonl(p):
    return [json.loads(l) for l in (RES / p).read_text(encoding="utf8").splitlines() if l.strip()]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def legend_below(ax, handles=None, labels=None, ncol=1, y=-0.30):
    """Legend centred under one axis, outside the plotting area."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)


def fig_legend(fig, handles, labels, ncol, y=0.0):
    """One legend for the whole figure, under all panels."""
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)


# ------------------------------------------------------------------ Task 1: quality vs packed bytes
def fig_t1_tradeoff():
    rows = {r["condition"]: r for r in rcsv("task1/tables/summary_all_conditions.csv")}
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.42))
    groups = [("P1 magnitude", ["p1_mag_s25", "p1_mag_s50", "p1_mag_s75"], C2, "o", "-"),
              ("P2 Wanda", ["p2_wanda_s25", "p2_wanda_s50", "p2_wanda_s75"], C1, "o", "-"),
              ("P3 layer-wise", ["p3_s50", "p3_s75"], C7, "D", "none"),
              ("Wanda 2:4", ["p2_wanda_2of4"], C5, "s", "none"),
              ("Q1 RTN", ["q1_rtn_int8", "q1_rtn_int4", "q1_rtn_int3"], C4, "^", "--"),
              ("Q2 AWQ", ["q2_awq_int8", "q2_awq_int4", "q2_awq_int3"], C3, "^", "--"),
              ("Q3 mixed", ["q3_int4budget", "q3_int3budget"], C6, "v", "none")]
    for ax, col, ylab, logy in [(axs[0], "wiki_ppl", "WikiText-2 PPL (log)", True),
                                (axs[1], "hs512_acc_norm", "acc_norm (%)", False)]:
        for lab, cs, c, mk, ls in groups:
            x = [float(rows[k]["total_MB"]) for k in cs]
            y = [float(rows[k][col]) * (1 if logy else 100) for k in cs]
            ax.plot(x, y, marker=mk, ls=ls, color=c, label=lab, mec="white", mew=0.5, ms=4.4)
        fx, fy = float(rows["fp16"]["total_MB"]), float(rows["fp16"][col]) * (1 if logy else 100)
        ax.plot([fx], [fy], marker="*", color=INK, ms=7, ls="none", label="FP16")
        ax.axhline(fy, color=INK2, lw=0.6, ls=":")
        ax.set_xlabel("packed model size incl. metadata (MB)")
        ax.set_ylabel(ylab)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(10, 3e6)
        else:
            ax.axhline(25, color=INK2, lw=0.7, ls="-.", label="chance (25%)")
            ax.set_ylim(22, 64)
    axs[0].set_title("(a) Perplexity vs. storage")
    axs[1].set_title("(b) HellaSwag vs. storage (first 512)")
    h, l = axs[1].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.5)
    fig_legend(fig, h, l, ncol=5, y=0.02)
    save(fig, "t1_tradeoff")


# ------------------------------------------------------------------ Task 1: sensitivity and allocation
def fig_t1_alloc():
    dense = rjson("task1/sensitivity/dense_analysis.json")["layers"]
    probe = rjson("task1/sensitivity/p3_block_dnll.json")
    sel = rjson("task1/selection/p3_selection.json")
    L = len(dense)
    fig = plt.figure(figsize=(W, 1.42))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.05, 1.05], wspace=0.95)
    ax = fig.add_subplot(gs[0])
    owl = np.array([dense[l]["owl_outlier_ratio"]["5.0"] for l in range(L)])
    fis = np.array([sum(dense[l]["proj"][p]["per_sparsity"]["0.5"]["wanda_fisher_err"] for p in PROJS) for l in range(L)])
    dn75 = np.array(probe["dnll"]["0.75"])
    for v, lab, c in [(owl, "OWL outlier ratio", C4), (np.log(fis), "Fisher-weighted error (50%)", C1), (np.log(dn75), r"block $\Delta$NLL (75%)", C2)]:
        z = (v - v.min()) / (v.max() - v.min())
        ax.plot(range(L), z, color=c, label=lab, lw=1.0)
    ax.set_xlabel("block")
    ax.set_ylabel("normalised sensitivity")
    ax.set_title("(a) P3 sensitivity")
    ax.set_ylim(0, 1.05)
    ha, la = ax.get_legend_handles_labels()
    ax = fig.add_subplot(gs[1])
    for tgt, c in [("0.5", C1), ("0.75", C7)]:
        ch = sel["chosen"][tgt]
        run = [r for r in sel["runs"] if str(r["target"]) == tgt and r["sensitivity"] == ch["sensitivity"] and r["lambda"] == ch["lambda"]][0]
        ax.step(range(L), np.array(run["block_sparsity"]) * 100, where="mid", color=c,
                label=f"P3 at {int(float(tgt)*100)}% ($\\lambda$={ch['lambda']})")
        ax.axhline(float(tgt) * 100, color=c, lw=0.6, ls=":")
    ax.axhspan(85, 92, color=GRID, lw=0)
    ax.axhspan(3, 10, color=GRID, lw=0)
    ax.set_ylim(3, 92)
    ax.set_xlabel("block")
    ax.set_ylabel("block sparsity (%)")
    ax.set_title("(b) P3 allocation")
    hb, lb = ax.get_legend_handles_labels()
    rec = rjson("task1/conditions/q2_awq_int3/compress_records.json")
    sens = np.array([[math.log10(rec[l]["proj"][p]["fisher_err"]) for l in range(L)] for p in PROJS])
    ax = fig.add_subplot(gs[2])
    im = ax.imshow(sens, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_yticks(range(len(PROJS)), [p.replace("_proj", "") for p in PROJS], fontsize=6.2)
    ax.set_xticks(range(0, L, 9))
    ax.set_xlabel("block")
    ax.set_title("(c) Q3 sensitivity")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("log$_{10}$ error", fontsize=6.2, labelpad=3)
    cb.ax.tick_params(labelsize=6)
    ax = fig.add_subplot(gs[3])
    bm = rjson("task1/conditions/q3_int3budget/summary.json")["compression"]["bits_map"]
    arr = np.array([[{2: 0, 3: 1, 4: 2, 8: 3}[bm[f"{l}:{p}"]] for l in range(L)] for p in PROJS])
    im = ax.imshow(arr, aspect="auto", cmap=BITS_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.set_yticks(range(len(PROJS)), [p.replace("_proj", "") for p in PROJS], fontsize=6.2)
    ax.set_xticks(range(0, L, 9))
    ax.set_xlabel("block")
    ax.set_title("(d) Q3 bits (INT3 budget)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], fraction=0.05, pad=0.03)
    cb.ax.set_yticklabels(["2", "3", "4", "8"], fontsize=6)
    cb.set_label("bits", fontsize=6.2)
    fig_legend(fig, ha + hb, la + lb, ncol=3, y=-0.17)
    save(fig, "t1_alloc")


def fig_a_t1extra():
    dense = rjson("task1/sensitivity/dense_analysis.json")["layers"]
    L = len(dense)
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.85), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    xs = np.arange(len(PROJS))
    for i, (s, c) in enumerate([("0.25", C4), ("0.5", C1), ("0.75", C7)]):
        m = [np.mean([dense[l]["proj"][p]["per_sparsity"][s]["jaccard_mag_wanda"] for l in range(L)]) for p in PROJS]
        lo = [np.min([dense[l]["proj"][p]["per_sparsity"][s]["jaccard_mag_wanda"] for l in range(L)]) for p in PROJS]
        hi = [np.max([dense[l]["proj"][p]["per_sparsity"][s]["jaccard_mag_wanda"] for l in range(L)]) for p in PROJS]
        ax.errorbar(xs + (i - 1) * 0.22, m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt="o", color=c, ms=3, lw=0.8,
                    capsize=1.2, label=f"{int(float(s)*100)}% sparsity")
    ax.set_xticks(xs, [p.replace("_proj", "") for p in PROJS])
    ax.set_ylabel("overlap (Jaccard)")
    ax.set_title("(a) Magnitude vs. Wanda masks")
    legend_below(ax, ncol=3, y=-0.18)
    ax = axs[1]
    bm = rjson("task1/conditions/q3_int4budget/summary.json")["compression"]["bits_map"]
    arr = np.array([[{2: 0, 3: 1, 4: 2, 8: 3}[bm[f"{l}:{p}"]] for l in range(L)] for p in PROJS])
    im = ax.imshow(arr, aspect="auto", cmap=BITS_CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.set_yticks(range(len(PROJS)), [p.replace("_proj", "") for p in PROJS])
    ax.set_xticks(range(0, L, 3))
    ax.set_xlabel("block")
    ax.set_title("(b) Q3 bits (INT4 budget)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], fraction=0.04, pad=0.02)
    cb.ax.set_yticklabels(["2", "3", "4", "8"])
    cb.set_label("bits")
    fig.tight_layout(w_pad=1.5)
    save(fig, "a_t1extra")


# ------------------------------------------------------------------ Task 2 Part A
def fig_t2_attn():
    bench = rjsonl("task2/partA/bench.jsonl")
    err = rcsv("task2/tables/partA_errors.csv")
    Ls = [256, 512, 1024, 2048, 4096, 8192]
    impls = [("dense", "explicit dense", C2, "o"), ("tiled", "tiled online softmax (Python)", C7, "s"),
             ("sdpa_math", "SDPA math", C4, "v"), ("sdpa_default", "SDPA default (memory-efficient)", C1, "^")]
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.7))
    for impl, lab, c, mk in impls:
        e = [float(r["out_rel_fro_err"]) for L in Ls for r in err if r["L"] == str(L) and r["dtype"] == "float16" and r["impl"] == impl]
        if e:
            axs[0].plot(Ls[:len(e)], e, marker=mk, color=c, label=lab)
        pts = [(b["L"], b["forward_backward"]) for b in bench if b["dtype"] == "float16" and b["impl"] == impl and b["forward_backward"]["status"] == "ok"]
        axs[1].errorbar([p[0] for p in pts], [p[1]["mean_ms"] for p in pts], yerr=[p[1]["std_ms"] for p in pts], marker=mk, color=c, capsize=1, label=lab)
        axs[2].plot([p[0] for p in pts], [p[1]["peak_allocated_MiB"] for p in pts], marker=mk, color=c, label=lab)
    floor = [float(r["out_rel_fro_err"]) for L in Ls for r in err if r["L"] == str(L) and r["dtype"] == "float16" and r["impl"] == "reference_fp32_vs_fp64"]
    axs[0].plot(Ls[:len(floor)], floor, color=INK2, ls=":", lw=0.9, label="FP32 reference vs. FP64")
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("sequence length $L$")
        ax.set_xticks(Ls, ["256", "512", "1k", "2k", "4k", "8k"])
    axs[0].set_ylabel("relative output error")
    axs[0].set_title("(a) FP16 error vs. FP32")
    axs[1].set_ylabel("forward+backward (ms)")
    axs[1].set_title("(b) Latency")
    axs[2].set_ylabel("peak allocated (MiB)")
    axs[2].set_title("(c) Peak memory")
    h, l = axs[2].get_legend_handles_labels()
    hf, lf = axs[0].get_legend_handles_labels()
    h, l = h + [hf[-1]], l + [lf[-1]]
    fig.tight_layout(w_pad=1.0)
    fig_legend(fig, h, l, ncol=3, y=0.02)
    save(fig, "t2_attn")


# ------------------------------------------------------------------ Task 2 Part B
def fig_t2_mqar():
    runs = RES / "task2/partB/runs"
    fig = plt.figure(figsize=(W, 1.46))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    series = [("dense_mixed_K16", "dense", C1), ("window_mixed_K16", "window (mixed data)", C2), ("dilated_mixed_K16", "local+dilated", C4),
              ("linear_mixed_K16", "linear", C7), ("b3_hybrid_l1w16_mixed_K16", "B3 hybrid", C8)]
    for cfg, lab, c in series:
        for i, s in enumerate((6304, 6305, 6306)):
            d = rjsonl(f"task2/partB/runs/{cfg}_s{s}/dev_curve.jsonl")
            ax.plot([r["step"] for r in d], [r["K16/mixed"]["acc"] for r in d], color=c, marker="o", ms=2.2, lw=0.9,
                    alpha=0.95, label=lab if i == 0 else None)
    ax.axhline(1 / 16, color=INK2, lw=0.7, ls=":", label="$1/K$ (random value)")
    ax.set_xlabel("optimizer update")
    ax.set_ylabel("dev accuracy ($K$=16, mixed)")
    ax.set_title("(a) Development accuracy")
    h, l = ax.get_legend_handles_labels()
    ax = fig.add_subplot(gs[1])
    for cfg, lab, c in [("linear_mixed_K16", "linear", C7), ("b3_hybrid_l1w16_mixed_K16", "B3 hybrid", C8), ("window_mixed_K16", "window (mixed data)", C2)]:
        for i, s in enumerate((6304, 6305, 6306)):
            lg = rjsonl(f"task2/partB/runs/{cfg}_s{s}/train_log.jsonl")
            st = np.array([r["step"] for r in lg])
            lo = np.convolve([r["loss"] for r in lg], np.ones(10) / 10, mode="same")
            ax.plot(st[5:-5], lo[5:-5], color=c, lw=0.8)
    ax.axhline(math.log(16), color=INK2, lw=0.7, ls="--")
    ax.set_ylim(0, 4.4)
    ax.set_xlabel("optimizer update")
    ax.set_ylabel("training loss")
    ax.set_title("(b) Training loss")
    h.append(Line2D([], [], color=INK2, lw=0.7, ls="--"))
    l.append("ln 16 plateau")
    ax = fig.add_subplot(gs[2])
    models = [("dense_mixed_K16", "dense K16"), ("dense_mixed_K4", "dense K4"), ("window_near_K16", "win. near K16"),
              ("window_mixed_K16", "win. mixed K16"), ("dilated_mixed_K16", "dilated K16"), ("linear_mixed_K4", "linear K4"),
              ("linear_mixed_K16", "linear K16"), ("b3_hybrid_l1w16_mixed_K16", "B3 K16")]
    bins = ["acc_bin_0_32", "acc_bin_32_64", "acc_bin_64_128", "acc_bin_128_256"]
    Ks = ["K4", "K8", "K16"]
    arr = np.zeros((len(models), len(Ks) * len(bins)))
    for i, (cfg, _) in enumerate(models):
        for kk, K in enumerate(Ks):
            for bb, b in enumerate(bins):
                v = [json.loads((runs / f"{cfg}_s{s}" / "test_summary.json").read_text())[f"{K}/mixed"][b] for s in (6304, 6305, 6306)]
                arr[i, kk * 4 + bb] = np.mean(v)
    im = ax.imshow(arr, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(models)), [m[1] for m in models], fontsize=6.2)
    ax.set_xticks([1.5, 5.5, 9.5], ["test K4", "test K8", "test K16"], fontsize=6.4)
    for kk in (1, 2):
        ax.axvline(kk * 4 - 0.5, color="white", lw=1.6)
    ax.set_xlabel("4 distance bins per load (near $\\rightarrow$ far)", fontsize=6.4)
    ax.grid(False)
    ax.set_title("(c) Accuracy by distance and load")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("test accuracy", fontsize=6.4)
    fig_legend(fig, h, l, ncol=4, y=-0.17)
    save(fig, "t2_mqar")


# ------------------------------------------------------------------ Task 2 Part C
def fig_t2_kv():
    bd = rcsv("task2/tables/partC_breakdown.csv")
    pols = [("fp16_full", "FP16 full cache", INK2), ("evict_sink_recent", "sink+recent eviction", C2), ("evict_question", "question-aware eviction", C1),
            ("int4_tokenwise", "INT4 token-wise", C8), ("int4_kivi", "INT4 channel-K/token-V", C3), ("hybrid_int2", "hybrid FP16+INT2", C7)]
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.42), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axs[0]
    groups = [("target_tokens", "2048", "2k"), ("target_tokens", "4096", "4k"), ("position", "start", "start"), ("position", "middle", "mid"),
              ("position", "end", "end"), ("distractors", "0", "0"), ("distractors", "2", "2"), ("distractors", "8", "8")]
    wd = 0.13
    for i, (p, lab, c) in enumerate(pols):
        y = [100 * float([r for r in bd if r["factor"] == f and r["level"] == l and r["metric"] == "correct"][0][p]) for f, l, _ in groups]
        ax.bar(np.arange(len(groups)) + (i - 2.5) * wd, y, width=wd * 0.92, color=c, label=lab)
    ax.set_xticks(range(len(groups)), [g[2] for g in groups], fontsize=6.4)
    for x in (1.5, 4.5):
        ax.axvline(x, color=INK2, lw=0.5)
    ax.set_xlabel("length  |  evidence position  |  distractors", fontsize=6.6)
    ax.set_ylabel("exact match (%)")
    ax.set_title("(a) Retrieval accuracy")
    ax.set_ylim(0, 105)
    hp, lp = ax.get_legend_handles_labels()
    ko = rcsv("task2/tables/partC_kv_outlier.csv")
    ko = [r for r in ko if r["layer"].isdigit()]
    ly = [int(r["layer"]) for r in ko]
    ax = axs[1]
    ax.plot(ly, [float(r["K top/median channel max-abs"]) for r in ko], color=C8, marker="o", ms=2.2)
    ax.plot(ly, [float(r["V top/median channel max-abs"]) for r in ko], color=C1, marker="s", ms=2.2)
    ax.set_yscale("log")
    ax.set_xlabel("layer")
    ax.set_ylabel("top/median channel max")
    ax.set_title("(b) Channel outliers")
    ax = axs[2]
    ax.plot(ly, [float(r["K INT4 err token-wise"]) for r in ko], color=C8, marker="o", ms=2.2)
    ax.plot(ly, [float(r["K INT4 err channel-wise"]) for r in ko], color=C8, marker="o", ms=2.2, ls="--", mfc="white")
    ax.plot(ly, [float(r["V INT4 err token-wise"]) for r in ko], color=C1, marker="s", ms=2.2)
    ax.set_yscale("log")
    ax.set_xlabel("layer")
    ax.set_ylabel("INT4 relative error")
    ax.set_title("(c) Quantization error")
    hd = [Line2D([], [], color=C8, marker="o", ms=2.5), Line2D([], [], color=C8, marker="o", ms=2.5, ls="--", mfc="white"),
          Line2D([], [], color=C1, marker="s", ms=2.5)]
    ld = ["keys (token-wise in c)", "keys, channel-wise (c)", "values (token-wise in c)"]
    fig.tight_layout(w_pad=1.0)
    fig_legend(fig, hp + hd, lp + ld, ncol=3, y=0.02)
    save(fig, "t2_kv")


# ------------------------------------------------------------------ Task 3 alignment (appendix)
def fig_t3_align():
    ab = rcsv("task3/tables/align_breakdown.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.55), sharey=True)
    bins = ["1-16", "17-32", "33-64", "65-192"]
    for ax, (w, wl) in zip(axs, [("math", "(a) GSM8K maths"), ("familiar", "(b) familiar templates"), ("shifted", "(c) held-out templates")]):
        for d, lab, c, mk in [("original", "original 0.5B draft", INK2, "o"), ("offpolicy", "off-policy (mean of 2 seeds)", C1, "s"),
                              ("onpolicy", "on-policy (mean of 2 seeds)", C2, "^")]:
            rows = [[r for r in ab if r["bank"] == "teacher" and r["workload"] == w and r["bin"] == b and r["draft"] == d][0] for b in bins]
            ax.plot(range(4), [float(r["tv"]) for r in rows], marker=mk, color=c, label=lab)
        n = [[r for r in ab if r["bank"] == "teacher" and r["workload"] == w and r["bin"] == b and r["draft"] == "original"][0]["n"] for b in bins]
        ax.set_xticks(range(4), [f"{b}\n($n$={k})" for b, k in zip(bins, n)], fontsize=6)
        ax.set_title(wl)
        ax.set_xlabel("response position")
    axs[0].set_ylabel("TV(target, draft)")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.8)
    fig_legend(fig, h, l, ncol=3, y=0.02)
    save(fig, "t3_align")


# ------------------------------------------------------------------ Task 3 cost
def fig_t3_cost():
    rb = rcsv("task3/tables/spec_round_breakdown.csv")
    sm = rcsv("task3/tables/spec_speedup_model.csv")
    sb = rcsv("task3/tables/spec_bootstrap.csv")
    sc = [r for r in rcsv("task3/tables/spec_costs.csv") if r["context_len"] == "128"][0]
    ab = rcsv("task3/tables/align_breakdown.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.55), gridspec_kw={"width_ratios": [1.05, 1.1, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.55, wspace=0.42)
    ax = axs[0]
    bins = ["1-16", "17-32", "33-64", "65-192"]
    wl = [("math", "maths"), ("familiar", "familiar"), ("shifted", "held-out")]
    xs = [wi * 5 + bi for wi in range(3) for bi in range(4)]
    for k, (dr, lab, c) in enumerate([("offpolicy", "off-policy", C1), ("onpolicy", "on-policy", C2)]):
        y = []
        for w, _ in wl:
            for bn in bins:
                g = lambda d_: float([r for r in ab if r["bank"] == "teacher" and r["workload"] == w and r["bin"] == bn and r["draft"] == d_][0]["tv"])
                y.append(g(dr) - g("original"))
        ax.bar(np.array(xs) + (k - 0.5) * 0.4, y, width=0.38, color=c, label=lab)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks([1.5, 6.5, 11.5], [w[1] for w in wl])
    ax.set_ylabel("$\Delta$TV vs. original")
    ax.set_xlabel("workload (4 position bins)", fontsize=6.6)
    ax.set_title("(a) Alignment change")
    legend_below(ax, ncol=2, y=-0.56)
    ax = axs[1]
    parts = [("prefill_ms/token", "prefill", INK2), ("draft_ms/token", "draft", C2), ("verify_ms/token", "verify", C1),
             ("accept_ms/token", "accept", C3), ("cache_ms/token", "cache", C4), ("host_ms/token", "host", C5)]
    labels, x = [], 0
    for d, dl in [("original", "orig."), ("offpolicy_s6304", "off"), ("onpolicy_s6304", "on")]:
        for g in ("2", "4"):
            r = [q for q in rb if q["draft"] == d and q["gamma"] == g][0]
            bottom = 0
            for k, lab, c in parts:
                v = float(r[k])
                ax.bar(x, v, bottom=bottom, color=c, width=0.7, label=lab if x == 0 else None, edgecolor="white", linewidth=0.4)
                bottom += v
            ax.plot([x - 0.38, x + 0.38], [float(r["target_only_ms/token"])] * 2, color=INK, lw=1.2,
                    label="target only" if x == 0 else None)
            labels.append(f"{dl}\n$\\gamma$={g}")
            x += 1
    ax.set_xticks(range(x), labels, fontsize=5.8)
    ax.set_ylabel("ms per output token")
    ax.set_title("(b) Time per token")
    hh, ll = ax.get_legend_handles_labels()
    keep = [i for i, t in enumerate(ll) if t in ("prefill", "draft", "verify", "target only")]
    legend_below(ax, [hh[i] for i in keep], [ll[i] for i in keep], ncol=2, y=-0.64)
    ax = axs[2]
    c = float(sc["c"])
    a = np.linspace(0.6, 1.0, 200)
    for g, col in [(2, C1), (4, C7)]:
        v = float(sc[f"v_g{g}"])
        s = (1 + sum(a ** j for j in range(1, g + 1))) / (g * c + v)
        ax.plot(a, s, color=col, lw=1.0, label=f"model, $\\gamma$={g}")
        be = float([r for r in sm if r["draft"] == "original" and r["gamma"] == str(g)][0]["break_even_alpha"])
        ax.axvline(be, color=col, lw=0.6, ls=":")
        first = True
        for r in [q for q in sm if q["gamma"] == str(g)]:
            lab = f"{r['draft']}: per-token speedup vs same-session target-only"
            ci = [q for q in sb if q["comparison"] == lab and q["gamma"] == str(g)][0]
            m = float(r["measured_S_per_token"])
            ax.errorbar([float(r["alpha (accepted/examined)"])], [m], yerr=[[m - float(ci["ci95_lo"])], [float(ci["ci95_hi"]) - m]],
                        fmt="o" if g == 2 else "s", color=col, ms=2.8, lw=0.7, capsize=1, mec="white", mew=0.3,
                        label=f"measured, $\\gamma$={g}" if first else None)
            first = False
    ax.axhline(1, color=INK, lw=0.7)
    ax.set_xlim(0.78, 1.0)
    ax.set_ylim(0.75, 1.35)
    ax.set_xlabel(r"acceptance $\alpha$")
    ax.set_ylabel(r"speedup per token")
    ax.set_title("(c) Speedup vs. acceptance")
    legend_below(ax, ncol=2, y=-0.56)
    save(fig, "t3_cost")


# ------------------------------------------------------------------ appendix figures
def fig_a_markov():
    j = rcsv("task3/tables/sampler_joint.csv")
    fig, ax = plt.subplots(figsize=(W, 1.6))
    x = np.arange(len(j))
    ax.bar(x - 0.27, [float(r["exact_p"]) for r in j], width=0.27, color=INK2, label="exact target joint")
    ax.bar(x, [float(r["correct_empirical"]) for r in j], width=0.27, color=C1, label="correct sampler, $\\gamma$=2 ($n$=100,000)")
    ax.bar(x + 0.27, [float(r["negative_residual_p_empirical"]) for r in j], width=0.27, color=C8, label="residual := $p$ (negative control)")
    ax.set_xticks(x, [r["sequence"] for r in j], rotation=90, fontsize=5.8)
    ax.set_xlabel("length-3 sequence over symbols {0,1,2}")
    ax.set_ylabel("probability")
    legend_below(ax, ncol=3, y=-0.42)
    save(fig, "a_markov")


def fig_a_distill():
    fig, ax = plt.subplots(figsize=(W * 0.62, 1.7))
    for r, lab, c, ls in [("offpolicy_s6304", "off-policy 6304", C1, "-"), ("offpolicy_s6305", "off-policy 6305", C1, "--"),
                          ("onpolicy_s6304", "on-policy 6304", C2, "-"), ("onpolicy_s6305", "on-policy 6305", C2, "--")]:
        lg = rjsonl(f"task3/distill/{r}/train_log.jsonl")
        tok = np.cumsum([x["n_tokens"] for x in lg])
        lo = np.array([x["loss_kl_per_token"] for x in lg])
        sm = np.convolve(lo, np.ones(8) / 8, mode="valid")
        ax.plot(tok[7:] / 1000, sm, color=c, ls=ls, lw=0.9, label=lab)
    ax.set_xlabel("teacher-scored tokens (thousands)")
    ax.set_ylabel("forward KL per token")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "a_distill")


if __name__ == "__main__":
    for f in [fig_t1_tradeoff, fig_t1_alloc, fig_a_t1extra, fig_t2_attn, fig_t2_mqar, fig_t2_kv, fig_t3_align, fig_t3_cost, fig_a_markov, fig_a_distill]:
        f()
        print("ok", f.__name__)
