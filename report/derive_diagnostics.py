"""Derive the post-hoc diagnostic aggregates the report quotes, from saved results.

Every value written here is a deterministic function of files under results/.
Output: report/derived/diagnostics.json (a saved, reproducible result file).

    python report/derive_diagnostics.py            # write
    python report/derive_diagnostics.py --check    # recompute and compare (used by verify_numbers.py)
"""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "derived" / "diagnostics.json"

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(p):
    return json.loads((RES / p).read_text(encoding="utf8"))


def jsonl(p):
    return [json.loads(l) for l in (RES / p).read_text(encoding="utf8").splitlines() if l.strip()]


def task1():
    d = load("task1/sensitivity/dense_analysis.json")["layers"]
    out = {}
    # window counts (scored tokens per independently evaluated window)
    for suite, f in [("wiki", "wikitext2_windows.jsonl"), ("c4", "c4_validation_windows.jsonl")]:
        w = jsonl(f"task1/conditions/fp16/{f}")
        n = sum(x["n"] for x in w)
        out[f"{suite}_windows"] = len(w)
        out[f"{suite}_scored_tokens"] = n
        out[f"{suite}_mean_tokens_per_window"] = n / len(w)
    # RQ1: magnitude vs Wanda mask overlap and isolated output errors
    for s in ["0.25", "0.5", "0.75"]:
        jac = [d[l]["proj"][p]["per_sparsity"][s]["jaccard_mag_wanda"] for l in range(len(d)) for p in PROJS]
        ratio = [d[l]["proj"][p]["per_sparsity"][s]["magnitude_rel_out_err"]
                 / d[l]["proj"][p]["per_sparsity"][s]["wanda_rel_out_err"] for l in range(len(d)) for p in PROJS]
        out[f"jaccard_mean_s{s}"] = statistics.fmean(jac)
        out[f"jaccard_min_s{s}"] = min(jac)
        out[f"jaccard_max_s{s}"] = max(jac)
        out[f"iso_err_ratio_mag_over_wanda_median_s{s}"] = statistics.median(ratio)
        out[f"wanda_lower_iso_err_frac_s{s}"] = sum(r > 1 for r in ratio) / len(ratio)
        for p in PROJS:
            out[f"jaccard_{p}_s{s}"] = statistics.fmean(d[l]["proj"][p]["per_sparsity"][s]["jaccard_mag_wanda"] for l in range(len(d)))
    sp = [d[l]["proj"][p]["spearman_abs_vs_wanda"] for l in range(len(d)) for p in PROJS]
    out["spearman_mag_wanda_mean"] = statistics.fmean(sp)
    out["spearman_mag_wanda_min"] = min(sp)
    # activation-norm outliers per input site (q/k/v share an input, gate/up share an input)
    for site, p in [("attn_in", "q_proj"), ("o_in", "o_proj"), ("mlp_in", "gate_proj"), ("down_in", "down_proj")]:
        v = [d[l]["proj"][p]["act_norm_max_over_median"] for l in range(len(d))]
        out[f"actnorm_{site}_median_over_layers"] = statistics.median(v)
        out[f"actnorm_{site}_max_over_layers"] = max(v)
        out[f"actnorm_{site}_argmax_layer"] = max(range(len(v)), key=lambda i: v[i])
    v = [d[l]["proj"]["down_proj"]["act_norm_top1pct_share"] for l in range(len(d))]
    out["actnorm_down_top1pct_share_max"] = max(v)
    # isolated block-removal dNLL (one block pruned at a time) vs the joint dNLL of uniform Wanda
    probe = load("task1/sensitivity/p3_block_dnll.json")
    for s, c in [("0.5", "p2_wanda_s50"), ("0.75", "p2_wanda_s75")]:
        iso = probe["dnll"][s]
        joint = load(f"task1/conditions/{c}/summary.json")["calibration_c4_nll"] - probe["base_nll"]
        out[f"iso_block_dnll_sum_s{s}"] = sum(iso)
        out[f"iso_block_dnll_max_s{s}"] = max(iso)
        out[f"iso_block_dnll_argmax_s{s}"] = max(range(len(iso)), key=lambda i: iso[i])
        out[f"joint_dnll_s{s}"] = joint
        out[f"joint_over_iso_sum_s{s}"] = joint / sum(iso)
    for c in ["p1_mag_s50", "p2_wanda_s50", "p2_wanda_s75", "p3_s50", "p3_s75", "p2_wanda_2of4"]:
        rec = load(f"task1/conditions/{c}/compress_records.json")
        out[f"hidden_drift_last_{c}"] = rec[-1]["hidden_drift_rel"]
        out[f"block_err_mean_{c}"] = statistics.fmean(r["block_rel_err"] for r in rec)
    # calibration output error of quantizers (mean block relative error over 28 blocks) and AWQ alpha usage
    for c in ["q1_rtn_int4", "q2_awq_int4", "q1_rtn_int3", "q2_awq_int3", "q3_int4budget", "q3_int3budget"]:
        rec = load(f"task1/conditions/{c}/compress_records.json")
        out[f"block_err_mean_{c}"] = statistics.fmean(r["block_rel_err"] for r in rec)
    for c in ["q2_awq_int4", "q2_awq_int3"]:
        rec = load(f"task1/conditions/{c}/compress_records.json")
        al = [g["alpha"] for r in rec for g in r["groups"].values()]
        out[f"awq_alpha_zero_frac_{c}"] = sum(a == 0.0 for a in al) / len(al)
        out[f"awq_alpha_median_{c}"] = statistics.median(al)
        out[f"awq_groups_{c}"] = len(al)
    # P3 allocation extremes
    sel = load("task1/selection/p3_selection.json")
    for tgt, ch in sel["chosen"].items():
        run = [r for r in sel["runs"] if str(r["target"]) == tgt and r["sensitivity"] == ch["sensitivity"] and r["lambda"] == ch["lambda"]][0]
        bs = run["block_sparsity"]
        out[f"p3_s{tgt}_block_min"] = min(bs)
        out[f"p3_s{tgt}_block_max"] = max(bs)
        out[f"p3_s{tgt}_block_argmin"] = min(range(len(bs)), key=lambda i: bs[i])
        lams = sorted({r["lambda"] for r in sel["runs"] if str(r["target"]) == tgt})
        out[f"p3_s{tgt}_lambda_grid_max"] = lams[-1]
        out[f"p3_s{tgt}_chosen_at_grid_edge"] = int(ch["lambda"] == lams[-1])
    # Q3 bit histogram by projection type
    for b in ["int4budget", "int3budget"]:
        bm = load(f"task1/conditions/q3_{b}/summary.json")["compression"]["bits_map"]
        for p in PROJS:
            v = [bm[f"{l}:{p}"] for l in range(len(d))]
            out[f"q3_{b}_meanbits_{p}"] = statistics.fmean(v)
    return out


def task2():
    out = {}
    runs = RES / "task2/partB/runs"
    # plateau escape: first logged update at which the 100-update moving mean of training accuracy reaches 0.5
    names = [f"linear_mixed_K16_s{s}" for s in (6304, 6305, 6306)] + [f"b3_hybrid_l1w16_mixed_K16_s{s}" for s in (6304, 6305, 6306)]
    for n in names:
        log = jsonl(f"task2/partB/runs/{n}/train_log.jsonl")
        acc = [x["train_acc"] for x in log]
        esc = None
        for i in range(9, len(acc)):
            if statistics.fmean(acc[i - 9:i + 1]) >= 0.5:
                esc = log[i]["step"]
                break
        out[f"escape_step_{n}"] = esc if esc is not None else -1
        out[f"final_loss_{n}"] = statistics.fmean(x["loss"] for x in log[-10:])
    out["ln16"] = math.log(16)
    # B3 pre-registered predictions, evaluated from saved test/dev results
    def test(n):
        return json.loads((runs / n / "test_summary.json").read_text())
    hyb = [f"b3_hybrid_l1w16_mixed_K16_s{s}" for s in (6304, 6305, 6306)]
    acc16 = [test(n)["K16/mixed"]["acc"] for n in hyb]
    out["b3_test_K16mixed_seeds_min"] = min(acc16)
    out["b3_test_K16mixed_seeds_max"] = max(acc16)
    out["b3_P1_pass"] = int(statistics.fmean(acc16) >= 0.95 and min(acc16) >= 0.90)
    dev2000 = []
    for n in hyb:
        for l in (runs / n / "dev_curve.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r["step"] == 2000:
                dev2000.append(r["K16/mixed"]["acc"])
    out["b3_dev2000_max"] = max(dev2000)
    out["b3_P2_pass"] = int(sum(a >= 0.5 for a in dev2000) >= 2)
    bins = ["acc_bin_0_32", "acc_bin_32_64", "acc_bin_64_128", "acc_bin_128_256"]
    bin_means = [statistics.fmean(test(n)["K16/mixed"][b] for n in hyb) for b in bins]
    far = statistics.fmean(test(n)["K16/far"]["acc"] for n in hyb)
    out["b3_bin_range"] = max(bin_means) - min(bin_means)
    out["b3_far_mean"] = far
    out["b3_P3_pass"] = int(out["b3_bin_range"] <= 0.05 and far >= 0.90)
    import csv
    with open(RES / "task2/tables/partB_bootstrap.csv", newline="") as f:
        row = [r for r in csv.DictReader(f) if r["comparison"].startswith("b3_hybrid_l1w16_mixed_K16 - linear_mixed_K16") and r["test_cell"] == "K16/mixed"][0]
    out["b3_P4_pass"] = int(float(row["ci95_lo_pp"]) > 0)
    k4 = statistics.fmean(test(n)["K4/mixed"]["acc"] for n in hyb)
    k8 = statistics.fmean(test(n)["K8/mixed"]["acc"] for n in hyb)
    out["b3_P5_pass"] = int(k4 >= 0.95 and k8 >= 0.95)
    out["b3_falsified"] = int(sum(a < 0.2 for a in acc16) >= 2)
    out["b3_n_pass"] = sum(out[f"b3_P{i}_pass"] for i in range(1, 6))
    # linear K16 seed finals (test, K16/mixed)
    for s in (6304, 6305, 6306):
        out[f"linear_K16_test_mixed_s{s}"] = test(f"linear_mixed_K16_s{s}")["K16/mixed"]["acc"]
    # KV outlier diagnostic: across-layer summaries
    with open(RES / "task2/tables/partC_kv_outlier.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r["layer"].isdigit()]
    kt = [float(r["K INT4 err token-wise"]) for r in rows]
    kc = [float(r["K INT4 err channel-wise"]) for r in rows]
    km = [float(r["K top/median channel max-abs"]) for r in rows]
    vm = [float(r["V top/median channel max-abs"]) for r in rows]
    out["kv_layers"] = len(rows)
    out["kv_K_err_tok_mean"] = statistics.fmean(kt)
    out["kv_K_err_chan_mean"] = statistics.fmean(kc)
    out["kv_K_err_ratio_mean"] = statistics.fmean(a / b for a, b in zip(kt, kc))
    out["kv_K_topmed_max"] = max(km)
    out["kv_K_topmed_median"] = statistics.median(km)
    out["kv_V_topmed_median"] = statistics.median(vm)
    out["kv_V_topmed_max"] = max(vm)
    return out


def task3():
    out = {}
    import csv
    with open(RES / "task3/tables/distill_cost.csv", newline="") as f:
        rows = {r["run"]: r for r in csv.DictReader(f)}
    off = statistics.fmean(float(rows[r]["run_wall_s"]) for r in ("offpolicy_s6304", "offpolicy_s6305"))
    on = statistics.fmean(float(rows[r]["run_wall_s"]) for r in ("onpolicy_s6304", "onpolicy_s6305"))
    offt = statistics.fmean(float(rows[r]["total_s (wall + pool + merge)"]) for r in ("offpolicy_s6304", "offpolicy_s6305"))
    ont = statistics.fmean(float(rows[r]["total_s (wall + pool + merge)"]) for r in ("onpolicy_s6304", "onpolicy_s6305"))
    out["onoff_run_wall_ratio"] = on / off
    out["onoff_total_ratio"] = ont / offt
    with open(RES / "task3/tables/spec_main.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for g in ("2", "4"):
        a = [float(r["accepted/examined"]) for r in rows if r["gamma"] == g]
        s = [float(r["measured_S_per_token"]) for r in rows if r["gamma"] == g]
        out[f"alpha_min_g{g}"], out[f"alpha_max_g{g}"] = min(a), max(a)
        out[f"S_min_g{g}"], out[f"S_max_g{g}"] = min(s), max(s)
    with open(RES / "task3/tables/spec_costs.csv", newline="") as f:
        c = [float(r["c"]) for r in csv.DictReader(f)]
    out["c_min"], out["c_max"] = min(c), max(c)
    with open(RES / "task3/tables/spec_round_breakdown.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for g in ("2", "4"):
        sh = [float(r["draft_ms/token"]) / sum(float(r[k]) for k in ("prefill_ms/token", "draft_ms/token", "verify_ms/token", "accept_ms/token", "cache_ms/token", "host_ms/token")) for r in rows if r["gamma"] == g]
        out[f"draft_share_min_g{g}"], out[f"draft_share_max_g{g}"] = min(sh), max(sh)
    return out


def compute():
    return {"task1": task1(), "task2": task2(), "task3": task3()}


if __name__ == "__main__":
    new = compute()
    if "--check" in sys.argv:
        old = json.loads(OUT.read_text())
        bad = [(t, k) for t in new for k in new[t] if old.get(t, {}).get(k) != new[t][k]]
        print(f"derived diagnostics: {len(bad)} mismatches")
        sys.exit(1 if bad else 0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(new, indent=1))
    print("wrote", OUT, sum(len(v) for v in new.values()), "values")
