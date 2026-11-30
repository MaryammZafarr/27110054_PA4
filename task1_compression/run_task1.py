"""Task 1 orchestrator. Every stage saves its outputs and is skipped on re-run if they exist,
so a Kaggle session that times out can be resumed by running the same command again.

    python -m task1_compression.run_task1 --data-root atml-pa4-datasets --out results/task1 --stages all

Stage order (each depends on the previous ones):
  baseline  fisher  dense  p1  p2  p3_probe  p3_select  p3  nm  q1  q2  q3_select  q3  analysis
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from . import config as C
from .data import Task1Data, write_json, write_jsonl
from .evaluation import continuations, hellaswag, pooled, sequence_nll, window_nll
from .layerwise import LayerwiseRunner
from .modeling import (Snapshot, check_eligible, eligible_linears, environment, load_model, param_accounting,
                       seed_all)
from .pruning import (allocate_sparsity, exact_zero_counts, make_dense_analysis_fn, make_prune_fn,
                      uniform_zero_counts)
from .quantization import allocate_bits, make_quant_fn
from .resources import latency, sparse_kernel_probe, weight_memory_MiB
from .sensitivity import block_dnll_probe, fisher_output_diag
from .storage import nm24_bytes, quant_bytes, sparse_fp16_bytes

STAGES = ["baseline", "fisher", "dense", "p1", "p2", "p3_probe", "p3_select", "p3", "nm",
          "q1", "q2", "q3_select", "q3", "analysis"]


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def _peak_reset(dev):
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak(dev):
    return torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None


def _keys(d):
    """JSON cannot hold tuple keys: (layer, proj) -> 'layer:proj'."""
    return {f"{k[0]}:{k[1]}": v for k, v in d.items()}


def _unkeys(d):
    return {(int(k.split(":")[0]), k.split(":")[1]): v for k, v in d.items()}


class Ctx:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        seed_all(C.SEED)
        if args.smoke:
            from .tests.smoke import make_smoke
            self.model, self.tok, data_root = make_smoke(self.out / "_smoke_data")
            self.data = Task1Data(data_root)
            self.revision = "smoke-random-init"
        else:
            self.data = Task1Data(args.data_root)
            self.revision = self.data.revisions.get("model_base")
            self.model, self.tok = load_model(C.MODEL_ID, self.revision, args.device, torch.float16)
        self.device = next(self.model.parameters()).device
        self.snapshot = Snapshot(self.model)
        self.el = eligible_linears(self.model)
        self.shapes = {(e.layer, e.proj): e.shape for e in self.el}
        self.acct = param_accounting(self.model)
        self.calib = self.data.calib_ids
        self.dev = self.data.dev_ids
        self.token_pool = self.calib.reshape(-1)[:4096]
        self.n_layers = len(self.model.model.layers)

    # ------------------------------------------------------------------ helpers
    def path(self, *parts):
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def done(self, name):
        return (self.out / "conditions" / name / "summary.json").exists() and not self.args.force

    def load_json(self, *parts):
        return json.loads(self.out.joinpath(*parts).read_text())

    def fisher(self):
        if not hasattr(self, "_fisher"):
            self._fisher = torch.load(self.out / "sensitivity" / "fisher.pt", weights_only=False)
        return self._fisher

    def dense_stats(self):
        if not hasattr(self, "_dstats"):
            self._dstats = torch.load(self.out / "sensitivity" / "dense_act_stats.pt", weights_only=False)
        return self._dstats

    def restore(self):
        self.snapshot.restore(self.model)

    def runner(self, ids=None):
        return LayerwiseRunner(self.model, self.calib if ids is None else ids, C.CHUNK)

    # ------------------------------------------------------------------ storage descriptions
    def storage_dense(self):
        return {"kind": "dense_fp16", "total_bytes": self.acct["fp16_bytes_total"],
                "eligible_bytes": self.acct["fp16_bytes_eligible"],
                "non_eligible_fp16_bytes": self.acct["fp16_bytes_non_eligible"],
                "nominal_bits_per_eligible_weight": 16.0}

    def storage_sparse(self, nm=False):
        el_bytes, nnz_total, per = 0, 0, {}
        for e in self.el:
            nnz = int((e.module.weight != 0).sum())
            b = sparse_fp16_bytes(e.numel, nnz)
            el_bytes += b["total"]
            nnz_total += nnz
        n_el = self.acct["eligible_params"]
        out = {"kind": "sparse_fp16_mask_model",
               "eligible_bytes": el_bytes, "non_eligible_fp16_bytes": self.acct["fp16_bytes_non_eligible"],
               "total_bytes": el_bytes + self.acct["fp16_bytes_non_eligible"],
               "dense_fp16_with_zeros_total_bytes": self.acct["fp16_bytes_total"],
               "eligible_nonzeros": nnz_total, "eligible_nonzero_fraction": nnz_total / n_el,
               "achieved_sparsity": 1 - nnz_total / n_el,
               "nominal_bits_per_eligible_weight": 16.0 * nnz_total / n_el,
               "effective_bits_per_eligible_weight": 8 * el_bytes / n_el,
               "note": "1 mask bit per eligible weight + 16 bits per nonzero; executed as dense FP16"}
        if nm:
            nb = sum(nm24_bytes(e.numel)["total"] for e in self.el)
            out["nm24_compressed_estimate_total_bytes"] = nb + self.acct["fp16_bytes_non_eligible"]
        return out

    def storage_quant(self, bits_map, records=None):
        el_bytes = sum(quant_bytes(*self.shapes[k], b)["total"] for k, b in bits_map.items())
        packed = None
        if records is not None:
            packed = sum(r["proj"][p].get("bytes_packed", 0) for r in records for p in C.ELIGIBLE)
        n_el = self.acct["eligible_params"]
        nominal = sum(self.shapes[k][0] * self.shapes[k][1] * b for k, b in bits_map.items()) / n_el
        return {"kind": "groupwise_int_packed", "group_size": C.GROUP_SIZE,
                "eligible_bytes": el_bytes, "eligible_bytes_measured_by_packing": packed,
                "non_eligible_fp16_bytes": self.acct["fp16_bytes_non_eligible"],
                "total_bytes": el_bytes + self.acct["fp16_bytes_non_eligible"],
                "nominal_bits_per_eligible_weight": nominal,
                "effective_bits_per_eligible_weight": 8 * el_bytes / n_el,
                "bits_histogram": {str(b): sum(1 for v in bits_map.values() if v == b) for b in C.MIXED_BITS},
                "note": "packed integer codes + FP16 scales + b-bit zero-points; executed as de-quantized FP16"}

    # ------------------------------------------------------------------ evaluation of one condition
    def evaluate(self, name, storage, compress_info=None, full_hs=None, latency_on=None):
        a = self.args
        odir = self.out / "conditions" / name
        odir.mkdir(parents=True, exist_ok=True)
        full_hs = (name in C.FULL_HS_CONDITIONS) if full_hs is None else full_hs
        latency_on = (not a.skip_latency) if latency_on is None else latency_on
        t0 = time.perf_counter()
        _peak_reset(self.device)
        wiki = window_nll(self.model, self.data.wiki_windows, self.device)
        c4 = window_nll(self.model, self.data.c4_windows, self.device)
        n_hs = C.HS_FULL if full_hs else C.HS_DIAG
        hs_sum, hs_rows = hellaswag(self.model, self.tok, self.data.hellaswag, self.device, n_hs)
        cal = sequence_nll(self.model, self.calib, self.device)
        dev = sequence_nll(self.model, self.dev, self.device)
        eval_peak = _peak(self.device)
        nz = {f"{e.layer}:{e.proj}": int((e.module.weight != 0).sum()) for e in self.el}
        summary = {
            "condition": name,
            "wikitext2": pooled(wiki), "c4_validation": pooled(c4),
            "hellaswag": hs_sum, "calibration_c4_nll": cal["mean_nll"], "development_c4_nll": dev["mean_nll"],
            "storage": storage, "compression": compress_info or {},
            "eval_peak_allocated_MiB": eval_peak, "weight_memory_MiB": weight_memory_MiB(self.model),
            "eligible_nonzeros": sum(nz.values()),
            "eligible_nonzero_fraction": sum(nz.values()) / self.acct["eligible_params"],
            "eval_time_s": time.perf_counter() - t0,
        }
        if latency_on:
            summary["latency"] = latency(self.model, self.device, self.token_pool,
                                         prefill_lens=self.args.prefill_lens, reps=self.args.latency_reps)
        summary["continuations"] = continuations(self.model, self.tok, self.device)
        write_jsonl(odir / "wikitext2_windows.jsonl", wiki)
        write_jsonl(odir / "c4_validation_windows.jsonl", c4)
        write_jsonl(odir / "hellaswag_examples.jsonl", hs_rows)
        write_json(odir / "calib_dev_per_sequence.json", {"calibration": cal["per_sequence_nll_sum"],
                                                          "development": dev["per_sequence_nll_sum"]})
        write_json(odir / "nonzeros_per_projection.json", nz)
        write_json(odir / "summary.json", summary)
        print(f"[{name}] wiki ppl={summary['wikitext2']['ppl']:.3f}  c4 ppl={summary['c4_validation']['ppl']:.3f}  "
              f"hs acc_norm={hs_sum['acc_norm']:.4f} (n={hs_sum['n_examples']})  "
              f"MB={storage['total_bytes'] / 1e6:.1f}", flush=True)
        return summary

    def compress_summary(self, records, t_total, peak):
        return {"total_time_s": t_total, "stats_time_s": sum(r["stats_time_s"] for r in records),
                "compress_time_s": sum(r["compress_time_s"] for r in records), "peak_allocated_MiB": peak}


# ====================================================================== stages
def stage_baseline(ctx):
    if ctx.done("fp16"):
        return
    write_json(ctx.path("environment.json"), environment(ctx.model, ctx.revision))
    write_json(ctx.path("manifest_ids.json"), ctx.data.manifest())
    checks = {"eligible": check_eligible(ctx.model), "accounting": ctx.acct,
              "sparse_kernel_probe": sparse_kernel_probe(ctx.device)}
    ctx.restore()      # restore is a no-op on the unchanged model but checks the checksum path
    checks["restore_checksum_ok"] = True
    write_json(ctx.path("baseline_checks.json"), checks)
    ctx.evaluate("fp16", ctx.storage_dense())


def stage_fisher(ctx):
    p = ctx.path("sensitivity", "fisher.pt")
    if p.exists() and not ctx.args.force:
        return
    ctx.restore()
    F, meta = fisher_output_diag(ctx.model, ctx.calib, ctx.device)
    torch.save(F, p)
    write_json(ctx.path("sensitivity", "fisher_meta.json"), meta)
    print("fisher done", meta, flush=True)


def stage_dense(ctx):
    p = ctx.path("sensitivity", "dense_analysis.json")
    if p.exists() and not ctx.args.force:
        return
    ctx.restore()
    store = {}
    t0 = time.perf_counter()
    recs = ctx.runner().run(make_dense_analysis_fn(ctx.fisher(), store), gram=True, propagate="dense",
                            block_error=False)
    torch.save({"act_norm": store["act_norm"], "act_meanabs": store["act_meanabs"]},
               ctx.path("sensitivity", "dense_act_stats.pt"))
    write_json(p, {"time_s": time.perf_counter() - t0, "layers": recs})


def _prune_run(ctx, method, zero_counts, structure="unstructured", gram=True, track_drift=True):
    ctx.restore()
    _peak_reset(ctx.device)
    t0 = time.perf_counter()
    runner = ctx.runner()
    recs = runner.run(make_prune_fn(method, zero_counts, structure, ctx.fisher() if gram else None),
                      gram=gram, propagate="compressed", track_drift=track_drift, block_error=gram)
    _sync(ctx.device)
    return recs, ctx.compress_summary(recs, time.perf_counter() - t0, _peak(ctx.device))


def stage_uniform_prune(ctx, method, tag):
    for s in C.SPARSITIES:
        name = f"{tag}_s{int(round(100 * s))}"
        if ctx.done(name):
            continue
        zc = uniform_zero_counts(ctx.shapes, s)
        recs, info = _prune_run(ctx, method, zc)
        info.update({"method": method, "target_sparsity": s, "target_zeros": sum(zc.values())})
        write_json(ctx.path("conditions", name, "compress_records.json"), recs)
        ctx.evaluate(name, ctx.storage_sparse(), info)


def _p3_sensitivities(ctx, s):
    """Candidate per-block sensitivity vectors at target sparsity s (all from calibration data)."""
    dense = ctx.load_json("sensitivity", "dense_analysis.json")["layers"]
    owl = [L["owl_outlier_ratio"][str(C.OWL_M)] for L in dense]
    fis = [sum(L["proj"][p]["per_sparsity"][str(s)]["wanda_fisher_err"] for p in C.ELIGIBLE) for L in dense]
    probe = ctx.load_json("sensitivity", "p3_block_dnll.json")["dnll"][str(s)]
    return {"owl": (owl, False), "fisher_err": (fis, True), "block_dnll": (probe, min(probe) > 0)}


def stage_p3_probe(ctx):
    p = ctx.path("sensitivity", "p3_block_dnll.json")
    if p.exists() and not ctx.args.force:
        return
    ctx.restore()
    norms = ctx.dense_stats()["act_norm"]
    res = block_dnll_probe(ctx.model, ctx.snapshot, ctx.calib, ctx.device, norms, C.P3_SPARSITIES)
    write_json(p, res)


def stage_p3_select(ctx):
    """Development-split selection of (sensitivity measure, lambda) for each target sparsity.
    Criterion fixed in advance: lowest pooled NLL on the 32 C4 development sequences."""
    p = ctx.path("selection", "p3_selection.json")
    sel = json.loads(p.read_text()) if p.exists() and not ctx.args.force else {"runs": [], "chosen": {}}
    done = {(r["target"], r["sensitivity"], r["lambda"]) for r in sel["runs"]}
    for s in C.P3_SPARSITIES:
        base_zeros = uniform_zero_counts(ctx.shapes, s)
        target_total = sum(base_zeros.values())
        cands = _p3_sensitivities(ctx, s)
        grid = [("uniform", 0.0)] + [(n, lam) for n in C.P3_SENSITIVITIES for lam in C.P3_LAMBDAS]
        for name, lam in grid:
            if (s, name, lam) in done:
                continue
            if name == "uniform":
                alloc = [s] * ctx.n_layers
                zc = base_zeros
            else:
                vec, use_log = cands[name]
                alloc = allocate_sparsity(vec, s, lam, use_log=use_log)
                zc = exact_zero_counts(ctx.shapes, alloc, target_total)
            t0 = time.perf_counter()
            _prune_run(ctx, "wanda", zc, gram=False, track_drift=False)
            dev = sequence_nll(ctx.model, ctx.dev, ctx.device)["mean_nll"]
            sel["runs"].append({"target": s, "sensitivity": name, "lambda": lam, "block_sparsity": alloc,
                                "dev_nll": dev, "zeros": sum(zc.values()), "time_s": time.perf_counter() - t0})
            write_json(p, sel)
            print(f"  P3 select s={s} {name} lam={lam}: dev nll={dev:.4f}", flush=True)
        runs = [r for r in sel["runs"] if r["target"] == s and r["sensitivity"] != "uniform"]
        best = min(runs, key=lambda r: (r["dev_nll"], r["lambda"]))
        uni = next(r for r in sel["runs"] if r["target"] == s and r["sensitivity"] == "uniform")
        sel["chosen"][str(s)] = {"sensitivity": best["sensitivity"], "lambda": best["lambda"],
                                 "dev_nll": best["dev_nll"], "uniform_dev_nll": uni["dev_nll"],
                                 "criterion": "min development NLL over the fixed grid (ties -> smaller lambda)"}
    write_json(p, sel)


def stage_p3(ctx):
    sel = ctx.load_json("selection", "p3_selection.json")
    for s in C.P3_SPARSITIES:
        name = f"p3_s{int(round(100 * s))}"
        if ctx.done(name):
            continue
        ch = sel["chosen"][str(s)]
        vec, use_log = _p3_sensitivities(ctx, s)[ch["sensitivity"]]
        alloc = allocate_sparsity(vec, s, ch["lambda"], use_log=use_log)
        base = uniform_zero_counts(ctx.shapes, s)
        zc = exact_zero_counts(ctx.shapes, alloc, sum(base.values()))
        recs, info = _prune_run(ctx, "wanda", zc)
        info.update({"method": "wanda_nonuniform", "target_sparsity": s, "sensitivity": ch["sensitivity"],
                     "lambda": ch["lambda"], "block_sparsity": alloc, "sensitivity_values": vec,
                     "target_zeros": sum(zc.values()), "matched_to_p2_zeros": sum(base.values()),
                     "zeros_per_projection": _keys(zc)})
        assert sum(zc.values()) == sum(base.values())
        write_json(ctx.path("conditions", name, "compress_records.json"), recs)
        ctx.evaluate(name, ctx.storage_sparse(), info)


def stage_nm(ctx):
    name = "p2_wanda_2of4"
    if ctx.done(name):
        return
    recs, info = _prune_run(ctx, "wanda", None, structure="2:4")
    info.update({"method": "wanda_2of4", "target_sparsity": 0.5})
    write_json(ctx.path("conditions", name, "compress_records.json"), recs)
    ctx.evaluate(name, ctx.storage_sparse(nm=True), info)


def _quant_run(ctx, bits_map, grid, quantize=True):
    ctx.restore()
    _peak_reset(ctx.device)
    t0 = time.perf_counter()
    recs = ctx.runner().run(make_quant_fn(bits_map, grid, ctx.fisher(), quantize, ctx.model.config),
                            gram=True, propagate="dense", block_error=quantize)
    _sync(ctx.device)
    return recs, ctx.compress_summary(recs, time.perf_counter() - t0, _peak(ctx.device))


def stage_quant_uniform(ctx, tag, grid, bits_list, probe=False):
    for b in bits_list:
        name = f"{tag}_int{b}" + ("_probe" if probe else "")
        if ctx.done(name):
            continue
        bm = {k: b for k in ctx.shapes}
        recs, info = _quant_run(ctx, bm, grid)
        info.update({"method": tag, "bits": b, "alpha_grid": list(grid)})
        write_json(ctx.path("conditions", name, "compress_records.json"), recs)
        ctx.evaluate(name, ctx.storage_quant(bm, recs), info, full_hs=False if probe else None,
                     latency_on=False if probe else None)


def stage_q2(ctx):
    # 1) verify that the full-precision AWQ rescaling (no rounding) preserves the model's outputs
    p = ctx.path("sensitivity", "awq_fold_check.json")
    if not p.exists() or ctx.args.force:
        ctx.restore()
        x = ctx.calib[:4].to(ctx.device)
        with torch.no_grad():
            ref = ctx.model(x, use_cache=False).logits.float()
        recs, _ = _quant_run(ctx, {k: 4 for k in ctx.shapes}, C.AWQ_ALPHA_GRID, quantize=False)
        with torch.no_grad():
            new = ctx.model(x, use_cache=False).logits.float()
        write_json(p, {"logits_max_abs_diff": (new - ref).abs().max().item(),
                       "logits_rel_l2": ((new - ref).norm() / ref.norm()).item(),
                       "per_block_fold_check_rel": [r.get("fold_check_rel") for r in recs],
                       "per_block_fold_check_max_abs": [r.get("fold_check_max_abs") for r in recs],
                       "note": "scales chosen for INT4; weights NOT rounded; FP16 storage of folded tensors"})
    # 2) the three required bit widths, 3) a 2-bit probe used only as a Q3 sensitivity input
    stage_quant_uniform(ctx, "q2_awq", C.AWQ_ALPHA_GRID, C.BITS)
    stage_quant_uniform(ctx, "q2_awq", C.AWQ_ALPHA_GRID, (2,), probe=True)


def _q3_tables(ctx):
    names = {8: "q2_awq_int8", 4: "q2_awq_int4", 3: "q2_awq_int3", 2: "q2_awq_int2_probe"}
    err = {"fisher_err": {}, "rel_err": {}}
    for b, n in names.items():
        recs = ctx.load_json("conditions", n, "compress_records.json")
        for r in recs:
            for p in C.ELIGIBLE:
                k = (r["layer"], p)
                err["fisher_err"].setdefault(k, {})[b] = r["proj"][p]["fisher_err"]
                err["rel_err"].setdefault(k, {})[b] = r["proj"][p]["rel_out_err"]
    cost = {k: {b: quant_bytes(*ctx.shapes[k], b)["total"] for b in C.MIXED_BITS} for k in ctx.shapes}
    budgets = {}
    for tag, n in (("int4budget", "q2_awq_int4"), ("int3budget", "q2_awq_int3")):
        st = ctx.load_json("conditions", n, "summary.json")["storage"]
        budgets[tag] = {"total_bytes": st["total_bytes"], "eligible_bytes": st["eligible_bytes"]}
    return err, cost, budgets


def stage_q3_select(ctx):
    p = ctx.path("selection", "q3_selection.json")
    sel = json.loads(p.read_text()) if p.exists() and not ctx.args.force else {"runs": [], "chosen": {}}
    err, cost, budgets = _q3_tables(ctx)
    sel["budgets"] = budgets
    for tag, bud in budgets.items():
        for sens in C.Q3_SENSITIVITIES:
            if any(r["budget"] == tag and r["sensitivity"] == sens for r in sel["runs"]):
                continue
            ch, tot, est = allocate_bits(err[sens], cost, bud["eligible_bytes"])
            t0 = time.perf_counter()
            _quant_run(ctx, ch, C.AWQ_ALPHA_GRID)
            dev = sequence_nll(ctx.model, ctx.dev, ctx.device)["mean_nll"]
            sel["runs"].append({"budget": tag, "sensitivity": sens, "bits": _keys(ch), "eligible_bytes": tot,
                                "budget_eligible_bytes": bud["eligible_bytes"], "estimated_error": est,
                                "dev_nll": dev, "time_s": time.perf_counter() - t0})
            write_json(p, sel)
            print(f"  Q3 select {tag} {sens}: dev nll={dev:.4f} bytes={tot}/{bud['eligible_bytes']}", flush=True)
        runs = [r for r in sel["runs"] if r["budget"] == tag]
        best = min(runs, key=lambda r: r["dev_nll"])
        sel["chosen"][tag] = {"sensitivity": best["sensitivity"], "dev_nll": best["dev_nll"],
                              "criterion": "min development NLL"}
    write_json(p, sel)


def stage_q3(ctx):
    sel = ctx.load_json("selection", "q3_selection.json")
    _, _, budgets = _q3_tables(ctx)
    for tag in ("int4budget", "int3budget"):
        name = f"q3_{tag}"
        if ctx.done(name):
            continue
        ch = sel["chosen"][tag]
        run = next(r for r in sel["runs"] if r["budget"] == tag and r["sensitivity"] == ch["sensitivity"])
        bm = _unkeys(run["bits"])
        recs, info = _quant_run(ctx, bm, C.AWQ_ALPHA_GRID)
        st = ctx.storage_quant(bm, recs)
        assert st["total_bytes"] <= budgets[tag]["total_bytes"], "Q3 exceeds its Q2 budget"
        assert st["eligible_bytes_measured_by_packing"] == st["eligible_bytes"]
        info.update({"method": "awq_mixed_precision", "sensitivity": ch["sensitivity"], "bits_map": run["bits"],
                     "budget_total_bytes": budgets[tag]["total_bytes"]})
        write_json(ctx.path("conditions", name, "compress_records.json"), recs)
        ctx.evaluate(name, st, info)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="atml-pa4-datasets")
    ap.add_argument("--out", default="results/task1")
    ap.add_argument("--stages", default="all", help="comma list or 'all'")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--latency-reps", type=int, default=C.LATENCY_REPS)
    ap.add_argument("--smoke", action="store_true", help="tiny random model + synthetic data (CPU test)")
    args = ap.parse_args(argv)
    args.prefill_lens = C.PREFILL_LENS
    if args.smoke:
        args.device = "cpu"
        C.HS_FULL, C.HS_DIAG = 24, 12
        args.prefill_lens = (64, 128)
        args.latency_reps = 2
    stages = STAGES if args.stages == "all" else args.stages.split(",")
    ctx = Ctx(args) if any(s != "analysis" for s in stages) else None
    t0 = time.perf_counter()
    for s in stages:
        print(f"===== stage {s}  (t={time.perf_counter() - t0:.0f}s)", flush=True)
        if s == "baseline":
            stage_baseline(ctx)
        elif s == "fisher":
            stage_fisher(ctx)
        elif s == "dense":
            stage_dense(ctx)
        elif s == "p1":
            stage_uniform_prune(ctx, "magnitude", "p1_mag")
        elif s == "p2":
            stage_uniform_prune(ctx, "wanda", "p2_wanda")
        elif s == "p3_probe":
            stage_p3_probe(ctx)
        elif s == "p3_select":
            stage_p3_select(ctx)
        elif s == "p3":
            stage_p3(ctx)
        elif s == "nm":
            stage_nm(ctx)
        elif s == "q1":
            stage_quant_uniform(ctx, "q1_rtn", (0.0,), C.BITS)
        elif s == "q2":
            stage_q2(ctx)
        elif s == "q3_select":
            stage_q3_select(ctx)
        elif s == "q3":
            stage_q3(ctx)
        elif s == "analysis":
            from .analyze_task1 import analyze
            analyze(Path(args.out))
        else:
            raise ValueError(s)
    print(f"all requested stages finished in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
