"""Tables (markdown + CSV), paired bootstrap intervals, figures and fixed-rule qualitative examples for Task 3.

    python -m task3_speculative.analyze_task3 results/task3

CPU only; every section is skipped when its inputs do not exist yet (e.g. after launch 1).
Fixed rules used here (chosen before looking at results):
* main speed statistics: tag "main" (EOS-aware, cap 64), both repetitions averaged per prompt;
* measured speedup = per-token: speculative tokens/s / tokens/s of the target-only run timed in the same block
  (same session, adjacent, counterbalanced order). Changed after launch 2: the earlier sum-of-wall-time ratio did not
  normalise for the different output lengths that EOS-aware sampling produces (the target-only reference is one
  fixed draw per prompt and repetition); it is kept only as the column `wall_ratio_unnormalised`;
* draft-vs-draft speed comparisons use differences of these same-session speedups, never raw tokens/s, because the
  original draft (launch 1) and the distilled drafts (launch 2) were timed in different sessions;
* paired bootstrap: 10,000 resamples of prompts, statistic recomputed on the resampled prompt set;
* speed-model costs: isolated costs at the context length in COST_LENGTHS closest to the mean
  (prompt + output) length of the main benchmark; alpha = pooled accepted/examined of that draft and gamma;
* expected acceptance: mean 1 - TV over teacher-bank positions 1-64 of the matching workload;
* prefix-level disagreements: the 8 teacher-bank records (positions 1-64) with the largest
  |TV(off-policy) - TV(on-policy)| averaged over seeds, ties by prompt id then position;
* qualitative continuations: the first GSM8K, first familiar and first shifted test prompt (file order),
  gamma = 4, rep 0, every draft, and the target-only reference of the original-draft block.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config as C
from .data import read_jsonl

RUNS = C.run_names()
DRAFTS = ["original"] + RUNS


# ---------------------------------------------------------------------------------------------- helpers
def _w(out, name, rows, cols=None, title=None, note=None):
    if not rows:
        return
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    t = out / "tables"
    t.mkdir(parents=True, exist_ok=True)
    with open(t / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3e}"
        return "" if v is None else str(v).replace("|", "/")
    lines = ([f"### {title}", ""] if title else []) + ([note, ""] if note else [])
    lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    (t / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")   # LF on every OS


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else None


def _boot(diff_fn, units, B=None, seed=C.SEED):
    """Paired bootstrap over units (prompts): returns (estimate, lo, hi) of diff_fn(list_of_units)."""
    B = B or C.BOOTSTRAP_RESAMPLES
    units = list(units)
    est = diff_fn(units)
    rng = np.random.default_rng(seed)
    n = len(units)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = diff_fn([units[i] for i in idx])
        if v is not None:
            vals.append(v)
    if not vals or est is None:
        return est, None, None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _savefig(out, fig, name):
    f = out / "figures"
    f.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f / name, dpi=140)
    _plt().close(fig)


def _json(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


# ---------------------------------------------------------------------------------------------- sampler
def sampler(out):
    mc = _json(out / "checks" / "markov_chi2.json")
    if mc:
        _w(out, "sampler_chi2", [{"sampler": r["sampler"], "gamma": r["gamma"], "n": mc["setup"]["n_sequences"], "chi2": r["chi2"], "dof": r["dof"], "p_value": r["p_value"],
                                  "min_expected": r["min_expected"], "impossible_seqs": r["impossible_sequences"],
                                  "rejected_at_0.01": r["rejected_at_0.01"], "acceptance_examined": r["acceptance_examined"]}
                                 for r in mc["runs"]],
           title="Markov toy (3 symbols, order 2, length 3): Pearson chi-square of empirical joint vs exact target joint",
           note=f"overall pass = {mc['pass']}; TV(target joint, draft joint) = {mc['setup']['tv_target_vs_draft_joint']:.3f}")
        runs = {(r["sampler"], r["gamma"]): r for r in mc["runs"]}
        cor = runs.get(("correct", C.MARKOV_GAMMAS[0]))
        neg = runs.get(("negative_residual_is_p", C.MARKOV_GAMMAS[0]))
        if cor and neg:
            rows = [{"sequence": "".join(map(str, j["seq"])), "exact_p": j["exact_p"], "correct_empirical": j["empirical_p"],
                     "negative_residual_p_empirical": nj["empirical_p"]} for j, nj in zip(cor["joint"], neg["joint"])]
            _w(out, "sampler_joint", rows, title=f"Joint sequence probabilities (gamma = {C.MARKOV_GAMMAS[0]})")
            plt = _plt()
            fig, ax = plt.subplots(figsize=(10, 3.6))
            x = np.arange(len(rows))
            ax.bar(x - 0.27, [r["exact_p"] for r in rows], 0.27, label="exact target joint")
            ax.bar(x, [r["correct_empirical"] for r in rows], 0.27, label=f"speculative (correct), n={mc['setup']['n_sequences']:,}")
            ax.bar(x + 0.27, [r["negative_residual_p_empirical"] for r in rows], 0.27, label="negative control: residual := p")
            ax.set_xticks(x, [r["sequence"] for r in rows], rotation=90, fontsize=7)
            ax.set_ylabel("probability of length-3 sequence")
            ax.set_xlabel("sequence (symbols 0-2)")
            ax.legend(fontsize=8)
            _savefig(out, fig, "T1_markov_joint.png")
    en = _json(out / "checks" / "markov_exact_enumeration.json")
    if en:
        _w(out, "sampler_exact_enumeration", [{k: v for k, v in r.items() if k != "joint"} for r in en["runs"]],
           title="Markov toy: exact enumeration of every sampler branch (FP64, no random numbers) vs exact target joint",
           note=f"pass = {en['pass']} (correct: max |diff| < {en['tolerance']:g}; residual := p must differ)")
    ex = _json(out / "checks" / "markov_chi2_extra_seeds.json")
    if ex:
        sm = ex["summary"]
        rows = [{"seed": r["seed"], "gamma": r["gamma"], "n": ex["config"]["n_per_seed"], "chi2": r["chi2"],
                 "p_value": r["p_value"], "rejected_at_0.01": r["rejected_at_0.01"]} for r in ex["runs"]]
        rows.append({"seed": "pooled", "gamma": ex["config"]["gamma"], "n": sm["pooled"]["n"], "chi2": sm["pooled"]["chi2"],
                     "p_value": sm["pooled"]["p_value"], "rejected_at_0.01": sm["pooled"]["rejected_at_0.01"]})
        _w(out, "sampler_chi2_extra_seeds", rows, title="DIAGNOSTIC ONLY: Markov chi-square re-run with extra seeds",
           note=f"{ex['label']}; KS test of the p-values vs U(0,1): p = {sm['ks_uniform_p']:.3g}; "
                f"gamma-2 re-run of seed {ex['gamma_equivalence']['seed']} identical counts = "
                f"{ex['gamma_equivalence']['identical_counts']}")
    te = _json(out / "checks" / "toy_edge_cases.json")
    if te:
        _w(out, "sampler_edge_cases", [{k: v for k, v in c.items() if k != "counters"} for c in te["checks"]],
           title=f"Sampler edge cases on the Markov toy ({te['n_per_check']} sequences each)", note=f"pass = {te['pass']}")
    rc = _json(out / "checks" / "real_model_cache.json")
    if rc:
        rows = [dict(check="split_prefill", **r) for r in rc["split_prefill"]] + \
               [dict(check="crop_refeed", **r) for r in rc["crop_refeed"]] + \
               [dict(check="verify_vs_full_forward", **r) for r in rc["verify_vs_full_forward"]] + \
               [dict(check="left_padding", **rc["padding"])]
        _w(out, "sampler_real_cache", rows, title="Real-model cache checks (FP16; logit / log-prob differences)")
    rx = _json(out / "checks" / "real_exactness.json")
    if rx:
        _w(out, "sampler_real_exactness", [{"prompt_id": r["prompt_id"], "n": r["n"], "categories": r["n_categories"],
                                            "spec_p": r["spec_gamma4"]["p_value"], "spec_rejected": r["spec_gamma4"]["rejected_at_0.01"],
                                            "target_only_p": r["target_only"]["p_value"],
                                            "target_only_rejected": r["target_only"]["rejected_at_0.01"]} for r in rx["rows"]],
           title="Real models: two-token joint (top pairs + remainder) vs exact target probabilities, chi-square")


# ---------------------------------------------------------------------------------------------- distillation
def distillation(out):
    d = out / "distill"
    summ = {r: _json(d / r / "train_summary.json") for r in RUNS}
    summ = {k: v for k, v in summ.items() if v}
    if not summ:
        return
    pool = _json(d / "teacher_pool_cost.json") or {}
    merge = _json(out / "checks" / "merge_check.json") or {"runs": {}}
    pc = {r: _json(d / r / "param_counts.json") for r in summ}
    rows, cost_rows = [], []
    for r, s in summ.items():
        c = s["cost_s"]
        rows.append({"run": r, "updates": s["updates"], "planned": s["planned_updates"], "skipped": s["skipped_updates"],
                     "nonfinite": s["nonfinite_grad_updates"], "scored_math": s["scored_tokens_math"],
                     "scored_short": s["scored_tokens_short"], "presentations": s["presentations"],
                     "quota_truncated": s["quota_truncated"], "eos_terminated": s["eos_terminated"],
                     "mean_len_math": s["mean_generated_len"]["math"], "mean_len_short": s["mean_generated_len"]["short"],
                     "peak_MiB": s["peak_allocated_MiB"], "resumes": s["resumes"],
                     "adapter_params": pc[r]["adapter_params"], "backbone_params": pc[r]["backbone_params"]})
        share = pool.get("total_wall_s", 0.0) if r.startswith("offpolicy") else 0.0
        mg = merge["runs"].get(r, {}).get("cost_s", {}).get("merge", None)
        cost_rows.append({"run": r, "teacher_pool_generation_s (shared, full)": share,
                          "student_rollout_s": c.get("student_rollout", 0.0), "teacher_scoring_s": c.get("teacher_score", 0.0),
                          "student_fwd_bwd_s": c.get("student_fwd_bwd", 0.0), "optimizer_step_s": c.get("optimizer_step", 0.0),
                          "run_wall_s": s["wall_s"], "merge_s": mg,
                          "total_s (wall + pool + merge)": s["wall_s"] + share + (mg or 0.0)})
    _w(out, "distill_runs", rows, title="Distillation runs (40,000 teacher-scored tokens each)")
    _w(out, "distill_cost", cost_rows, title="Distillation cost components (seconds, synchronised timers)",
       note=f"teacher pool: {pool.get('responses')} responses ({pool.get('samples_per_prompt')} per prompt), "
            f"{pool.get('tokens')} tokens, shared by both off-policy seeds")
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for r in summ:
        log = read_jsonl(d / r / "train_log.jsonl")
        x = [l["scored_math"] + l["scored_short"] for l in log]
        ax[0].plot(x, [l["loss_kl_per_token"] for l in log], label=r, lw=1)
        ax[1].plot(x, [l["update"] for l in log], lw=1, label=r)
    ax[0].set_xlabel("teacher-scored tokens")
    ax[0].set_ylabel("forward KL per supervised token (nats)")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("teacher-scored tokens")
    ax[1].set_ylabel("optimizer updates")
    _savefig(out, fig, "T2_distill_curves.png")
    sel = _json(d / "checkpoint_selection.json")
    if sel:
        _w(out, "checkpoint_selection", [{"run": r, "update": c["update"], "dev_fkl": c["dev_fkl"],
                                          "chosen": c["update"] == v["chosen_update"]}
                                         for r, v in sel["runs"].items() for c in v["candidates"]],
           title=f"Checkpoints: rule '{sel['rule']}' (dev forward KL = diagnostic only)", note=sel["definition"])
    if merge["runs"]:
        _w(out, "merge_check", [{"run": r, "update": v["checkpoint_update"], "max_abs_logit_diff": v["max_abs_logit_diff"],
                                 "max_abs_logprob_diff": max(x["max_abs_logprob_diff"] for x in v["rows"]),
                                 "argmax_agreement": _mean([x["argmax_agreement"] for x in v["rows"]]),
                                 "mean_kl": _mean([x["mean_kl_unmerged_merged"] for x in v["rows"]]),
                                 "merge_s": v["cost_s"].get("merge")} for r, v in merge["runs"].items()],
           title="Merged FP16 vs unmerged (LoRA wrapper, FP16 autocast) logits on the same prompts")


# ---------------------------------------------------------------------------------------------- alignment
def alignment(out):
    rows = read_jsonl(out / "align" / "metrics.jsonl")
    if not rows:
        return
    keys = ("fkl", "rkl", "tv", "exp_accept", "greedy_agree")
    method = lambda d: d if d == "original" else d.split("_s")[0]  # noqa: E731
    short_pos = lambda r: r["position"] <= 64  # noqa: E731
    agg = defaultdict(list)
    for r in rows:
        agg[(r["bank"], r["draft"], "1-64" if short_pos(r) else "65-192")].append(r)
    main = []
    for (b, dname, span), rs in sorted(agg.items()):
        main.append({"bank": b, "draft": dname, "positions": span, "n": len(rs), **{k: _mean([x[k] for x in rs]) for k in keys}})
    _w(out, "align_main", main, title="Common-prefix alignment (token-weighted means over saved positions)")
    # method level with seed dispersion
    seeds = []
    for (b, span) in sorted({(k[0], k[2]) for k in agg}):
        for m in ("offpolicy", "onpolicy"):
            vals = {r: _mean([x["tv"] for x in agg.get((b, r, span), [])]) for r in RUNS if r.startswith(m)}
            vals = {k: v for k, v in vals.items() if v is not None}
            fk = {r: _mean([x["fkl"] for x in agg.get((b, r, span), [])]) for r in vals}
            if vals:
                seeds.append({"bank": b, "positions": span, "method": m, **{f"tv_{k[-5:]}": v for k, v in vals.items()},
                              "tv_seed_range": max(vals.values()) - min(vals.values()),
                              **{f"fkl_{k[-5:]}": v for k, v in fk.items()}})
    _w(out, "align_seeds", seeds, title="Training-seed dispersion of TV and forward KL")
    br = defaultdict(list)
    for r in rows:
        br[(r["bank"], r["workload"], r["bin"], method(r["draft"]))].append(r)
    _w(out, "align_breakdown", [{"bank": b, "workload": w, "bin": bn, "draft": d, "n": len(rs),
                                 **{k: _mean([x[k] for x in rs]) for k in keys}} for (b, w, bn, d), rs in sorted(br.items())],
       title="Alignment by workload and response-position bin (trained drafts averaged over seeds)")
    # figure: TV by position bin on the teacher bank, per workload
    plt = _plt()
    wl = ["math", "familiar", "shifted"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    bins = [f"{lo}-{hi}" for lo, hi in C.POSITION_BINS]
    for ax, w in zip(axes, wl):
        for d in ("original", "offpolicy", "onpolicy"):
            ys = [_mean([x["tv"] for x in br.get(("teacher", w, bn, d), [])]) for bn in bins]
            ax.plot(range(len(bins)), [np.nan if y is None else y for y in ys], marker="o", label=d)
        ax.set_xticks(range(len(bins)), bins)
        ax.set_title(f"teacher bank, {w}")
        ax.set_xlabel("response position bin")
    axes[0].set_ylabel("TV(p_target, q_draft)")
    axes[0].legend(fontsize=8)
    _savefig(out, fig, "T3_align_by_position.png")
    consistency(out, rows)
    disagreements(out, rows)
    align_bootstrap(out, rows)


def _boot_pooled_diff(sa, sb, n, B=None, seed=C.SEED):
    """Paired bootstrap over prompts of a token-weighted mean difference. sa, sb: per-prompt sums of the metric for
    the two drafts on the same positions; n: positions per prompt. All positions of a prompt are resampled together."""
    B = B or C.BOOTSTRAP_RESAMPLES
    idx = np.random.default_rng(seed).integers(0, len(n), (B, len(n)))
    d = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float((sa.sum() - sb.sum()) / n.sum()), float(lo), float(hi)


def align_bootstrap(out, rows):
    """Added after launch 2 (fixed comparisons, no selection): paired prompt bootstrap of alignment differences.
    Sign convention everywhere: first draft minus second. 'offpolicy'/'onpolicy' = mean of the two seeds' values at
    each position (every draft is scored on identical positions of a bank)."""
    keys = ("fkl", "rkl", "tv", "exp_accept", "greedy_agree")
    at = defaultdict(dict)
    for r in rows:
        at[(r["bank"], r["prompt_id"], r["position"])][r["draft"]] = r

    def val(rs, d, m):
        if d in ("offpolicy", "onpolicy"):
            return float(np.mean([rs[r][m] for r in RUNS if r.startswith(d)]))
        return rs[d][m]

    def compare(bank, span, a, b, m, workload=None):
        per = defaultdict(lambda: [0.0, 0.0, 0])
        for (bk, pid, pos), rs in at.items():
            if bk != bank or (span == "1-64") != (pos <= 64):
                continue
            if workload and next(iter(rs.values()))["workload"] != workload:
                continue
            u = per[pid]
            u[0] += val(rs, a, m)
            u[1] += val(rs, b, m)
            u[2] += 1
        if not per:
            return None
        arr = np.array([per[p] for p in sorted(per)])
        est, lo, hi = _boot_pooled_diff(arr[:, 0], arr[:, 1], arr[:, 2])
        return {"bank": bank, "positions": span, "workload": workload or "all", "comparison": f"{a} - {b}",
                "metric": m, "estimate": est, "ci95_lo": lo, "ci95_hi": hi, "prompts": len(per),
                "scored_positions": int(arr[:, 2].sum())}

    common = [b for b in ("teacher", "original_draft", "exact_spec_original_gamma4") if any(k[0] == b for k in at)]
    res = []
    for bank in common:
        for span in ("1-64", "65-192"):
            res += [compare(bank, span, "offpolicy", "onpolicy", m) for m in keys]
            res += [compare(bank, span, f"offpolicy_s{s}", f"onpolicy_s{s}", "tv") for s in C.TRAIN_SEEDS]
            res += [compare(bank, span, d, "original", "tv") for d in ("offpolicy", "onpolicy")]
    for w in ("math", "familiar", "shifted"):
        for a, b in (("offpolicy", "onpolicy"), ("offpolicy", "original"), ("onpolicy", "original")):
            res.append(compare("teacher", "1-64", a, b, "tv", workload=w))
    _w(out, "align_bootstrap", [r for r in res if r], title=f"Alignment differences on the common prefix banks: paired "
       f"bootstrap 95% intervals over prompts ({C.BOOTSTRAP_RESAMPLES} resamples)",
       note="token-weighted means; all positions of a prompt are resampled together; estimate = first draft minus "
            "second; offpolicy / onpolicy = seed-averaged; per-seed rows give the direction for each training seed. "
            "For tv, fkl, rkl lower is better; for exp_accept (= 1 - tv) and greedy_agree higher is better")
    cross = []
    for s in C.TRAIN_SEEDS:
        for bank in (f"student_onpolicy_s{s}", f"student_offpolicy_s{s}"):
            if not any(k[0] == bank for k in at):
                continue
            for span in ("1-64", "65-192"):
                for m in ("tv", "exp_accept"):
                    r = compare(bank, span, f"offpolicy_s{s}", f"onpolicy_s{s}", m)
                    if r:
                        r["rollouts_of"] = bank[len("student_"):]
                        cross.append(r)
    _w(out, "align_cross_eval", cross, title="Cross-evaluation on frozen student rollouts: off-policy minus on-policy "
       f"student of the same training seed, paired bootstrap over prompts ({C.BOOTSTRAP_RESAMPLES} resamples)",
       note="bank student_<run> holds rollouts sampled from <run> (its producing checkpoint is the final update); each "
            "student is scored on its own rollouts and on the other method's. Negative tv difference = the off-policy "
            "student is closer to the target on those prefixes")


def consistency(out, rows):
    """Teacher vs exact-speculative bank (same target law) and teacher vs original-draft bank (positive control)."""
    def per_prompt(bank, key, draft="original"):
        d = defaultdict(list)
        for r in rows:
            if r["bank"] == bank and r["draft"] == draft and r["position"] <= 64:
                d[r["prompt_id"]].append(r[key])
        return {k: float(np.mean(v)) for k, v in d.items()}

    def seq_len(bank):
        return {r["prompt_id"]: len(r["tokens"]) for r in read_jsonl(out / "banks" / f"{bank}_sequences.jsonl")}

    res = []
    rng = np.random.default_rng(C.SEED)
    for other in ("exact_spec_original_gamma4", "original_draft"):
        for stat, fa, fb in (("mean target entropy (pos 1-64)", per_prompt("teacher", "target_entropy"),
                              per_prompt(other, "target_entropy")),
                             ("mean TV original draft (pos 1-64)", per_prompt("teacher", "tv"), per_prompt(other, "tv")),
                             ("response length (cap 192)", seq_len("teacher"), seq_len(other))):
            common = sorted(set(fa) & set(fb))
            if not common:
                continue
            diff = np.array([fa[k] - fb[k] for k in common])
            obs = abs(diff.mean())
            flips = rng.choice([-1, 1], size=(C.BOOTSTRAP_RESAMPLES, len(diff)))
            p = float(((np.abs((flips * diff).mean(1)) >= obs - 1e-12).sum() + 1) / (C.BOOTSTRAP_RESAMPLES + 1))
            res.append({"comparison": f"teacher vs {other}", "statistic": stat, "prompts": len(common),
                        "teacher_mean": float(np.mean([fa[k] for k in common])),
                        "other_mean": float(np.mean([fb[k] for k in common])), "mean_diff": float(diff.mean()),
                        "sign_flip_p": p})
    if res:
        _w(out, "align_consistency", res, title="Distributional consistency: teacher bank vs exact-speculative bank "
           "(same target-prefix law) and vs original-draft bank (different law, positive control)",
           note=f"paired by prompt; two-sided sign-flip permutation test, {C.BOOTSTRAP_RESAMPLES} permutations")
        (out / "align").mkdir(exist_ok=True)
        (out / "align" / "consistency_check.json").write_text(json.dumps(res, indent=1))


def _decoder(out):
    try:
        from transformers import AutoTokenizer
        rev = (_json(out / "environment.json") or {}).get("target_revision")
        if (_json(out / "environment.json") or {}).get("smoke"):
            raise RuntimeError
        tok = AutoTokenizer.from_pretrained(C.TARGET_ID, revision=rev)
        return lambda ids: tok.decode(ids)
    except Exception:   # noqa: BLE001
        return lambda ids: " ".join(map(str, ids))


def disagreements(out, rows):
    by = defaultdict(dict)
    for r in rows:
        if r["bank"] == "teacher" and r["position"] <= 64:
            by[(r["prompt_id"], r["position"])][r["draft"]] = r
    cand = []
    for k, d in by.items():
        off = [d[r]["tv"] for r in RUNS if r.startswith("offpolicy") and r in d]
        on = [d[r]["tv"] for r in RUNS if r.startswith("onpolicy") and r in d]
        if off and on and "original" in d:
            cand.append((-abs(np.mean(off) - np.mean(on)), k, d))
    cand.sort(key=lambda t: (t[0], t[1]))
    if not cand:
        return
    dec = _decoder(out)
    bank = {(r["prompt_id"], r["position"]): r for r in read_jsonl(out / "banks" / "teacher.jsonl.gz")}
    rows_out = []
    for _, (pid, pos), d in cand[:8]:
        pre = bank[(pid, pos)]["response_prefix_token_ids"]
        rows_out.append({"prompt_id": pid, "position": pos, "prefix_tail": dec(pre[-12:]).replace("\n", "\\n"),
                         "target_top1": dec([d["original"]["target_top1"]]),
                         **{f"{r}_top1": dec([d[r]["draft_top1"]]) for r in DRAFTS if r in d},
                         **{f"tv_{r}": d[r]["tv"] for r in DRAFTS if r in d}})
    _w(out, "align_disagreements", rows_out, title="Aligned prefix-level disagreements (fixed rule: 8 teacher-bank "
       "positions with the largest |TV(off) - TV(on)|, seed-averaged)")


# ---------------------------------------------------------------------------------------------- speculative
def _spec_rows(out, tag):
    rows = []
    for f in sorted((out / "spec").glob(f"{tag}_*.jsonl")):
        rows += [r for r in read_jsonl(f) if r.get("tag") == tag]
    return rows


def _tps(rs):
    """Pooled tokens per second of a list of runs."""
    return 1e3 * sum(r["output_tokens"] for r in rs) / max(sum(r["wall_ms"] for r in rs), 1e-9)


def _speedup(s, t, key="wall_ms"):
    """Per-token speedup: (target-only ms per token) / (speculative ms per token), pooled over runs."""
    ms_s = sum(r[key] for r in s) / max(sum(r["output_tokens"] for r in s), 1)
    ms_t = sum(r[key] for r in t) / max(sum(r["output_tokens"] for r in t), 1)
    return ms_t / ms_s if ms_s else None


SPEEDUP_NOTE = ("measured_S_per_token = speculative tokens/s / tokens/s of the target-only run timed in the same block "
                "(same session); wall_ratio_unnormalised = sum target-only wall / sum speculative wall, which ignores that "
                "the two modes emit different numbers of tokens under EOS-aware sampling (shown for reference only)")


def _per_prompt(rows, key, mode):
    d = defaultdict(list)
    for r in rows:
        if r["mode"] == mode and r.get(key) is not None:
            d[r["prompt_id"]].append(r[key])
    return {k: float(np.mean(v)) for k, v in d.items()}


def speculative(out):
    rows = _spec_rows(out, "main")
    if not rows:
        return
    costs = _json(out / "spec" / "isolated_costs.json")
    blocks = defaultdict(list)
    for r in rows:
        blocks[(r["draft"], r["gamma"])].append(r)
    main, model_rows, rb = [], [], []
    for (d, g), rs in sorted(blocks.items(), key=lambda kv: (DRAFTS.index(kv[0][0]) if kv[0][0] in DRAFTS else 99, kv[0][1])):
        s = [r for r in rs if r["mode"] == "spec"]
        t = [r for r in rs if r["mode"] == "target"]
        acc_ex = sum(r["accepted"] for r in s) / max(sum(r["examined"] for r in s), 1)
        tok_s, tok_t = sum(r["output_tokens"] for r in s), sum(r["output_tokens"] for r in t)
        wall_s, wall_t = sum(r["wall_ms"] for r in s), sum(r["wall_ms"] for r in t)
        main.append({"draft": d, "gamma": g, "runs": len(s), "accepted/examined": acc_ex,
                     "accepted/proposed": sum(r["accepted"] for r in s) / max(sum(r["proposed"] for r in s), 1),
                     "mean_accepted_prefix": sum(r["accepted"] for r in s) / max(sum(r["rounds"] for r in s), 1),
                     "target_passes/token": sum(r["target_passes"] for r in s) / max(tok_s, 1),
                     "draft_passes/token": sum(r["draft_passes"] for r in s) / max(tok_s, 1),
                     "target_only_passes/token": sum(r["target_passes"] for r in t) / max(tok_t, 1),
                     "mean_output_tokens": tok_s / len(s), "target_only_mean_output_tokens": tok_t / len(t),
                     "eos_rate": _mean([r["termination"] == "eos" for r in s]),
                     "cap_truncated_rate": _mean([r["termination"] == "cap" for r in s]),
                     "spec_tokens/s": 1e3 * tok_s / wall_s, "target_tokens/s": 1e3 * tok_t / wall_t,
                     "measured_S_per_token": _speedup(s, t),
                     "wall_ratio_unnormalised": wall_t / wall_s,
                     "mean per-prompt tps ratio": _mean([a["tokens_per_s"] / b["tokens_per_s"] for a, b in _pairs(s, t)
                                                          if a["tokens_per_s"] and b["tokens_per_s"]]),
                     "spec_latency_ms": wall_s / len(s), "target_latency_ms": wall_t / len(t),
                     "spec_peak_MiB": max(r["peak_allocated_MiB"] or 0 for r in s),
                     "target_peak_MiB": max(r["peak_allocated_MiB"] or 0 for r in t)})
        parts = ("prefill_ms", "draft_ms", "verify_ms", "accept_ms", "cache_ms", "host_ms")
        rb.append({"draft": d, "gamma": g, **{f"{k[:-3]}_ms/token": sum(r[k] for r in s) / max(tok_s, 1) for k in parts},
                   "rounds/token": sum(r["rounds"] for r in s) / max(tok_s, 1),
                   "target_only_ms/token": wall_t / max(tok_t, 1)})
        if costs:
            mean_ctx = _mean([r["prompt_len"] + r["output_tokens"] for r in s])
            crow = min(costs["rows"], key=lambda c: abs(c["context_len"] - mean_ctx))
            c_, v_ = crow["c"], crow[f"v_g{g}"]
            from .bench import break_even_alpha, predicted_speedup
            model_rows.append({"draft": d, "gamma": g, "cost_context_len": crow["context_len"], "c": c_, "v_gamma": v_,
                               "alpha (accepted/examined)": acc_ex, "predicted_S": predicted_speedup(acc_ex, g, c_, v_),
                               "measured_S_per_token": _speedup(s, t),
                               "measured_decode_S_per_token": _speedup(s, t, key="decode_ms"),
                               "wall_ratio_unnormalised": wall_t / wall_s,
                               "break_even_alpha": break_even_alpha(g, c_, v_)})
    _w(out, "spec_main", main, title="Speculative decoding, EOS-aware 64-token cap, 120 prompts x 2 repetitions",
       note=SPEEDUP_NOTE + ". spec_tokens/s of different drafts come from different sessions (original: launch 1); "
            "compare drafts through measured_S_per_token")
    _w(out, "spec_round_breakdown", rb, title="Time per output token by component (ms, synchronised timers)")
    _w(out, "spec_speedup_model", model_rows, title="Cost model: predicted S_gamma vs measured per-token speedup, "
       "break-even alpha",
       note="S_hat = (1 + sum_j alpha^j) / (gamma c + v_gamma) is a per-token cost ratio; alpha = pooled accepted/examined; "
            "c, v from isolated costs. measured_decode_S_per_token uses decode time only (prefill excluded). "
            + SPEEDUP_NOTE + ". break_even_alpha empty = no alpha in [0,1] gives a predicted speedup > 1")
    if costs:
        _w(out, "spec_costs", [{"context_len": c["context_len"], "target_step_ms": c["target_step"]["median_ms"],
                                "draft_step_ms": c["draft_step"]["median_ms"],
                                **{f"target_verify_g{g}_ms": c[f"target_verify_g{g}"]["median_ms"] for g in C.GAMMAS},
                                "target_prefill_ms": c["target_prefill"]["median_ms"],
                                "draft_prefill_ms": c["draft_prefill"]["median_ms"], "c": c["c"],
                                **{f"v_g{g}": c[f"v_g{g}"] for g in C.GAMMAS}, "reps": c["target_step"]["reps"]}
                               for c in costs["rows"]], title="Isolated per-step costs (median ms)")
    _bootstrap_spec(out, rows)
    _by_workload(out, rows)
    _figs_spec(out, main, rb, model_rows)
    fixed = _spec_rows(out, "fixed64")
    if fixed:
        fb = defaultdict(list)
        for r in fixed:
            fb[(r["draft"], r["gamma"])].append(r)
        _w(out, "spec_fixed64", [{"draft": d, "gamma": g,
                                  "spec_tokens/s": 1e3 * sum(r["output_tokens"] for r in rs if r["mode"] == "spec") /
                                  sum(r["wall_ms"] for r in rs if r["mode"] == "spec"),
                                  "target_tokens/s": 1e3 * sum(r["output_tokens"] for r in rs if r["mode"] == "target") /
                                  sum(r["wall_ms"] for r in rs if r["mode"] == "target"),
                                  "measured_S_per_token": _speedup([r for r in rs if r["mode"] == "spec"],
                                                                   [r for r in rs if r["mode"] == "target"]),
                                  "accepted/examined": sum(r.get("accepted", 0) for r in rs) / max(sum(r.get("examined", 0) for r in rs), 1),
                                  "runs": sum(r["mode"] == "spec" for r in rs)} for (d, g), rs in sorted(fb.items())],
           title=f"Fixed-64-token throughput diagnostic ({C.FIXED64_N} GSM8K prompts, EOS ignored for timing only)",
           note="measured_S_per_token = speculative tokens/s / tokens/s of the target-only run in the same block (same "
                "session); raw tokens/s of different drafts come from different sessions (original: launch 1)")
    um = _json(out / "spec" / "unmerged_timing.json")
    unm = [r for f in (out / "spec").glob("fixed64_*_unmerged.jsonl") for r in read_jsonl(f)]
    if um and unm:
        merged = [r for r in fixed if r["draft"] == um["run"] and r["rep"] == 0]
        rows_u = []
        for g in C.GAMMAS:
            a = [r for r in unm if r["gamma"] == g and r["mode"] == "spec"]
            b = [r for r in merged if r["gamma"] == g and r["mode"] == "spec"]
            if a and b:
                rows_u.append({"gamma": g, "unmerged_tokens/s": 1e3 * sum(r["output_tokens"] for r in a) / sum(r["wall_ms"] for r in a),
                               "merged_tokens/s": 1e3 * sum(r["output_tokens"] for r in b) / sum(r["wall_ms"] for r in b),
                               "unmerged_draft_ms/token": sum(r["draft_ms"] for r in a) / sum(r["output_tokens"] for r in a),
                               "merged_draft_ms/token": sum(r["draft_ms"] for r in b) / sum(r["output_tokens"] for r in b)})
        iso = [{"context_len": x["context_len"], "unmerged_draft_step_ms": x["draft_step"]["median_ms"],
                "merged_draft_step_ms": y["draft_step"]["median_ms"]}
               for x, y in zip(um["isolated_unmerged"], um["isolated_merged"])]
        _w(out, "spec_unmerged", rows_u + iso, title=f"Unmerged LoRA wrapper vs merged FP16 draft ({um['run']}, "
           f"update {um['checkpoint_update']}); not the primary speed comparison")


def _pairs(s, t):
    tk = {(r["gamma"], r["rep"], r["prompt_id"]): r for r in t}
    return [(a, tk[(a["gamma"], a["rep"], a["prompt_id"])]) for a in s if (a["gamma"], a["rep"], a["prompt_id"]) in tk]


def _bootstrap_spec(out, rows):
    def unit(draft, g):
        d = defaultdict(lambda: {"s_wall": 0.0, "t_wall": 0.0, "acc": 0, "ex": 0, "s_tok": 0, "t_tok": 0})
        for r in rows:
            if r["draft"] == draft and r["gamma"] == g:
                u = d[r["prompt_id"]]
                if r["mode"] == "spec":
                    u["s_wall"] += r["wall_ms"]
                    u["acc"] += r["accepted"]
                    u["ex"] += r["examined"]
                    u["s_tok"] += r["output_tokens"]
                else:
                    u["t_wall"] += r["wall_ms"]
                    u["t_tok"] += r["output_tokens"]
        return d
    def speed(u, ps):
        """Per-token speedup vs the same-session target-only run, pooled over the prompts ps."""
        ms_s = sum(u[p]["s_wall"] for p in ps) / max(sum(u[p]["s_tok"] for p in ps), 1)
        ms_t = sum(u[p]["t_wall"] for p in ps) / max(sum(u[p]["t_tok"] for p in ps), 1)
        return ms_t / ms_s if ms_s else None

    def acc(u, ps):
        return sum(u[p]["acc"] for p in ps) / max(sum(u[p]["ex"] for p in ps), 1)

    res = []
    for g in C.GAMMAS:
        units = {d: unit(d, g) for d in DRAFTS}
        units = {k: v for k, v in units.items() if v}
        for d, u in units.items():
            pids = sorted(u)
            est, lo, hi = _boot(lambda ps: speed(u, ps), pids)
            res.append({"comparison": f"{d}: per-token speedup vs same-session target-only", "gamma": g,
                        "estimate": est, "ci95_lo": lo, "ci95_hi": hi, "prompts": len(pids)})
        pairs = [(r, "original") for r in RUNS] + [(f"onpolicy_s{s}", f"offpolicy_s{s}") for s in C.TRAIN_SEEDS]
        for a, b in pairs:
            if a not in units or b not in units:
                continue
            ua, ub = units[a], units[b]
            pids = sorted(set(ua) & set(ub))
            for name, fn in (("accepted/examined", acc), ("per-token speedup (each vs its same-session target-only)", speed)):
                est, lo, hi = _boot(lambda ps: fn(ua, ps) - fn(ub, ps), pids)
                res.append({"comparison": f"{a} - {b}: {name}", "gamma": g, "estimate": est, "ci95_lo": lo,
                            "ci95_hi": hi, "prompts": len(pids)})
    _w(out, "spec_bootstrap", res, title=f"Paired bootstrap 95% intervals over prompts ({C.BOOTSTRAP_RESAMPLES} "
       "resamples; both repetitions pooled per prompt; training seeds reported separately)",
       note="speedups are per-token (speculative tokens/s / same-session target-only tokens/s, pooled over the resampled "
            "prompts); draft differences compare these speedups, not raw tokens/s, because the original draft was timed "
            "in a different session (launch 1)")


def _by_workload(out, rows):
    agg = defaultdict(list)
    for r in rows:
        agg[(r["draft"], r["gamma"], r["workload"])].append(r)
    res = []
    for (d, g, w), rs in sorted(agg.items()):
        s = [r for r in rs if r["mode"] == "spec"]
        t = [r for r in rs if r["mode"] == "target"]
        res.append({"draft": d, "gamma": g, "workload": w, "runs": len(s),
                    "accepted/examined": sum(r["accepted"] for r in s) / max(sum(r["examined"] for r in s), 1),
                    "mean_accepted_prefix": sum(r["accepted"] for r in s) / max(sum(r["rounds"] for r in s), 1),
                    "target_passes/token": sum(r["target_passes"] for r in s) / max(sum(r["output_tokens"] for r in s), 1),
                    "mean_output_tokens": _mean([r["output_tokens"] for r in s]),
                    "target_only_mean_output_tokens": _mean([r["output_tokens"] for r in t]),
                    "eos_rate": _mean([r["termination"] == "eos" for r in s]),
                    "measured_S_per_token": _speedup(s, t),
                    "measured_decode_S_per_token": _speedup(s, t, key="decode_ms"),
                    "wall_ratio_unnormalised": sum(r["wall_ms"] for r in t) / sum(r["wall_ms"] for r in s)})
    _w(out, "spec_by_workload", res, title="Speculative outcomes by workload",
       note=SPEEDUP_NOTE + ". On short extraction outputs the two per-token values bracket a length-matched speedup: the "
            "total one spreads prefill (draft + target for speculative runs) over fewer speculative tokens, the decode one "
            "leaves the draft's extra prefill out")
    lb = defaultdict(list)
    for r in rows:
        if r["mode"] == "spec":
            b = next((f"{lo}-{hi}" for lo, hi in C.OUTPUT_LENGTH_BINS if lo <= r["output_tokens"] <= hi), "other")
            lb[(r["draft"], r["gamma"], b)].append(r)
    _w(out, "spec_by_length", [{"draft": d, "gamma": g, "output_len_bin": b, "runs": len(rs),
                                "accepted/examined": sum(r["accepted"] for r in rs) / max(sum(r["examined"] for r in rs), 1),
                                "spec_tokens/s": 1e3 * sum(r["output_tokens"] for r in rs) / sum(r["wall_ms"] for r in rs)}
                               for (d, g, b), rs in sorted(lb.items())], title="Speculative outcomes by actual output length",
       note="raw speculative tokens/s within each bin; the original draft was timed in a different session (launch 1) "
            "from the distilled drafts, so compare bins within a draft, and drafts through measured_S_per_token")
    # expected (bank) vs measured (trajectories) acceptance
    al = read_jsonl(out / "align" / "metrics.jsonl")
    if al:
        exp = defaultdict(list)
        for r in al:
            if r["bank"] == "teacher" and r["position"] <= 64:
                exp[(r["draft"], r["workload"])].append(r["exp_accept"])
        em = [dict(x, expected_accept_teacher_bank=_mean(exp.get((x["draft"], x["workload"]), [None])))
              for x in res]
        _w(out, "expected_vs_measured", [{k: x[k] for k in ("draft", "gamma", "workload", "expected_accept_teacher_bank",
                                                             "accepted/examined", "target_passes/token")} for x in em],
           title="Expected one-token acceptance (1 - TV, teacher bank pos 1-64) vs measured accepted/examined")
        plt = _plt()
        fig, ax = plt.subplots(figsize=(5, 4))
        for g, mk in zip(C.GAMMAS, ("o", "s")):
            xs = [x for x in em if x["gamma"] == g and x["expected_accept_teacher_bank"] is not None]
            ax.scatter([x["expected_accept_teacher_bank"] for x in xs], [x["accepted/examined"] for x in xs], marker=mk,
                       label=f"gamma={g}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("expected acceptance 1 - TV (teacher bank)")
        ax.set_ylabel("measured accepted / examined")
        ax.legend(fontsize=8)
        _savefig(out, fig, "T4_expected_vs_measured.png")


def _figs_spec(out, main, rb, model_rows):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    parts = ("prefill", "draft", "verify", "accept", "cache", "host")
    x = np.arange(len(rb))
    bottom = np.zeros(len(rb))
    for p in parts:
        v = np.array([r[f"{p}_ms/token"] for r in rb])
        ax.bar(x, v, bottom=bottom, label=p)
        bottom += v
    ax.scatter(x, [r["target_only_ms/token"] for r in rb], color="k", marker="_", s=300, label="target-only", zorder=3)
    ax.set_xticks(x, [f"{r['draft']}\ng={r['gamma']}" for r in rb], fontsize=7)
    ax.set_ylabel("ms per output token")
    ax.legend(fontsize=7, ncol=7)
    _savefig(out, fig, "T5_round_breakdown.png")
    if model_rows:
        from .bench import predicted_speedup
        fig, ax = plt.subplots(figsize=(5.5, 4))
        a = np.linspace(0, 1, 101)
        for g in C.GAMMAS:
            ms = [m for m in model_rows if m["gamma"] == g]
            if not ms:
                continue
            ax.plot(a, [predicted_speedup(v, g, ms[0]["c"], ms[0]["v_gamma"]) for v in a], label=f"predicted, gamma={g}")
            ax.scatter([m["alpha (accepted/examined)"] for m in ms], [m["measured_S_per_token"] for m in ms],
                       label=f"measured, gamma={g} (5 drafts)")
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xlabel("acceptance alpha (pooled accepted / examined)")
        ax.set_ylabel("per-token speedup S\n(spec tok/s / same-session target-only tok/s)")
        ax.set_title("120 prompts x 2 reps, EOS-aware cap 64", fontsize=8)
        ax.legend(fontsize=7)
        _savefig(out, fig, "T6_speedup_pred_vs_meas.png")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bw = _json_rows(out / "tables" / "spec_by_workload.csv")
    if bw:
        labels = sorted({(r["draft"], r["gamma"]) for r in bw}, key=lambda t: (DRAFTS.index(t[0]) if t[0] in DRAFTS else 99, t[1]))
        for i, w in enumerate(("math", "familiar", "shifted")):
            ys = [next((float(r["measured_S_per_token"]) for r in bw if (r["draft"], r["gamma"]) == lb and r["workload"] == w),
                       np.nan) for lb in labels]
            ax.bar(np.arange(len(labels)) + (i - 1) * 0.27, ys, 0.27, label=w)
        ax.set_xticks(range(len(labels)), [f"{d.replace('_s', ' s')}\ng={g}".replace(" ", "\n", 1) for d, g in labels],
                      fontsize=7)
        ax.axhline(1, color="k", lw=0.8)
        ax.set_ylabel("per-token speedup vs\nsame-session target-only")
        ax.legend(fontsize=8, ncol=3, loc="lower right", framealpha=0.9)
        _savefig(out, fig, "T7_throughput_by_workload.png")


def _json_rows(p):
    if not Path(p).exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [dict(r, gamma=int(r["gamma"])) if "gamma" in r else r for r in csv.DictReader(f)]


# ---------------------------------------------------------------------------------------------- quality / costs
def quality(out):
    rows = read_jsonl(out / "quality" / "standalone.jsonl")
    if not rows:
        return
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], r["workload"])].append(r)
    order = ["target"] + DRAFTS

    def contained(r):
        """Post-hoc lenient diagnostic: the gold short-form answer appears as a standalone token anywhere."""
        if r["domain"] == "math":
            return None
        return bool(re.search(r"(?<![\w])" + re.escape(r["answer"]) + r"(?![\w])", r["text"], re.IGNORECASE))
    res = []
    for (m, w), rs in sorted(agg.items(), key=lambda kv: (order.index(kv[0][0]) if kv[0][0] in order else 99, kv[0][1])):
        res.append({"model": m, "workload": w, "responses": len(rs), "accuracy": _mean([r["correct"] for r in rs]),
                    "extractable": _mean([r["extractable"] for r in rs]), "truncated": _mean([r["truncated"] for r in rs]),
                    "format_compliant": _mean([r.get("format_compliant") for r in rs]),
                    "relaxed_match": _mean([r.get("correct_relaxed") for r in rs]),
                    "gold_contained_posthoc": _mean([contained(r) for r in rs]),
                    "mean_tokens": _mean([r["n_tokens"] for r in rs])})
    _w(out, "quality", res, title="Standalone answer quality (T = 1, caps 512 maths / 32 extraction, 2 repetitions)",
       note="measures each model on its own; speculative outputs are never used for this. accuracy = the required "
            "fixed extractor (maths: extracted number; extraction: exact format match). gold_contained_posthoc is a "
            "POST-HOC LENIENT DIAGNOSTIC added after launch 2: the gold answer appears as a standalone token anywhere in "
            "the response, whatever the format; it does not replace accuracy")
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[(r["model"], r["workload"])][r["prompt_id"]].append(float(r["correct"]))
    qb = []
    for w in ("math", "familiar", "shifted"):
        base = per.get(("original", w))
        for m in RUNS:
            cand = per.get((m, w))
            if not base or not cand:
                continue
            pids = sorted(set(base) & set(cand))
            est, lo, hi = _boot_pooled_diff(np.array([sum(cand[p]) for p in pids]), np.array([sum(base[p]) for p in pids]),
                                            np.array([len(cand[p]) for p in pids]))
            qb.append({"workload": w, "comparison": f"{m} - original", "metric": "accuracy", "estimate": est,
                       "ci95_lo": lo, "ci95_hi": hi, "prompts": len(pids)})
    _w(out, "quality_bootstrap", qb, title=f"Standalone accuracy vs the original draft: paired bootstrap 95% intervals "
       f"over prompts ({C.BOOTSTRAP_RESAMPLES} resamples, both repetitions pooled per prompt)")


def amortized(out):
    rows = _spec_rows(out, "main")
    dc = _json_rows(out / "tables" / "distill_cost.csv")
    if not rows or not dc:
        return
    def block(draft, g, mode):
        return [r for r in rows if r["draft"] == draft and r["gamma"] == g and r["mode"] == mode]
    res = []
    for row in dc:
        run = row["run"]
        train_s = float(row["total_s (wall + pool + merge)"])
        for g in C.GAMMAS:
            t_run, s_run = block(run, g, "target"), block(run, g, "spec")
            t_orig, s_orig = block("original", g, "target"), block("original", g, "spec")
            if not (t_run and s_run and t_orig and s_orig):
                continue
            S_run, S_orig = _speedup(s_run, t_run), _speedup(s_orig, t_orig)
            t_only = _mean([r["wall_ms"] for r in t_run])          # same-session target-only ms per request
            spec_req, orig_req = t_only / S_run, t_only / S_orig  # same request workload, the run's own session
            save_vs_orig = (orig_req - spec_req) / 1e3
            save_vs_target = (t_only - spec_req) / 1e3
            res.append({"run": run, "gamma": g, "training_cost_s": train_s,
                        "S_per_token": S_run, "original_S_per_token": S_orig,
                        "target_only_ms/request": t_only, "spec_ms/request (normalised)": spec_req,
                        "original_spec_ms/request (normalised)": orig_req,
                        "spec_ms/request (raw)": _mean([r["wall_ms"] for r in s_run]),
                        "saving_vs_original_s/request": save_vs_orig,
                        "break_even_requests_vs_original": train_s / save_vs_orig if save_vs_orig > 0 else None,
                        "saving_vs_target_only_s/request": save_vs_target,
                        "break_even_requests_vs_target_only": train_s / save_vs_target if save_vs_target > 0 else None})
    _w(out, "amortized_cost", res, title="Deployment break-even including distillation, teacher-pool and merge cost",
       note="normalised per-request time = target-only ms/request of the run's own block (mean over the 120-prompt "
            "EOS-aware benchmark, both reps) / per-token speedup, so the run and the original draft are compared on the "
            "same request workload in the same session; spec_ms/request (raw) is the unnormalised mean, for reference. "
            "Point estimates only: see spec_bootstrap for the uncertainty of the speedup differences. Empty break-even = "
            "never (no saving)")


def qualitative(out):
    rows = _spec_rows(out, "main")
    if not rows:
        return
    dec = _decoder(out)
    tp = {r["id"]: r for r in read_jsonl(out / "data" / "test_prompts.jsonl")}
    chosen = []
    for w in ("math", "familiar", "shifted"):
        cands = sorted((p for p in tp.values() if p["workload"] == w), key=lambda p: p["index"])
        if cands:
            chosen.append(cands[0]["id"])
    res = []
    for pid in chosen:
        ref = next((r for r in rows if r["prompt_id"] == pid and r["draft"] == "original" and r["gamma"] == 4
                    and r["rep"] == 0 and r["mode"] == "target"), None)
        if ref:
            res.append({"prompt_id": pid, "condition": "target-only (seed of rep 0)", "output_tokens": ref["output_tokens"],
                        "accepted/examined": None, "text": dec(ref["tokens"]).replace("\n", "\\n")[:300]})
        for d in DRAFTS:
            r = next((r for r in rows if r["prompt_id"] == pid and r["draft"] == d and r["gamma"] == 4 and r["rep"] == 0
                      and r["mode"] == "spec"), None)
            if r:
                res.append({"prompt_id": pid, "condition": f"speculative, draft={d}, gamma=4",
                            "output_tokens": r["output_tokens"], "accepted/examined": r["accepted_per_examined"],
                            "text": dec(r["tokens"]).replace("\n", "\\n")[:300]})
    _w(out, "qualitative", res, title="Matched-prompt continuations (fixed rule: first maths, familiar and shifted "
       "test prompt; gamma 4, rep 0; 64-token cap, so maths outputs are not complete solutions)")


def analyse(out):
    out = Path(out)
    for fn in (sampler, distillation, alignment, speculative, quality, amortized, qualitative):
        try:
            fn(out)
        except Exception as e:   # noqa: BLE001 - one broken section must not hide the others
            import traceback
            traceback.print_exc()
            print(f"analysis section {fn.__name__} failed: {e}", flush=True)
            raise
    print(f"analysis written to {out / 'tables'} and {out / 'figures'}", flush=True)


if __name__ == "__main__":
    analyse(sys.argv[1] if len(sys.argv) > 1 else "results/task3")
