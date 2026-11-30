"""Task 2 orchestrator. Every stage saves its outputs under --out and is skipped (or resumed at the finest saved
granularity: benchmark row, training run, prompt) when re-run, so a Kaggle session that times out can be
resumed with the same command.

    python -m task2_attention.run_task2 --data-root atml-pa4-datasets --out results/task2 --stages all1
    python -m task2_attention.run_task2 --smoke --out /tmp/t2smoke --stages all   # CPU end-to-end test

Stage groups:
  all1 = a_check a_bench b_data b_train b_eval b_sweep c_prep c1 c_eval c5_bench analysis   (Kaggle launch 1)
  all2 = c5_bench (re-attempts failed rows) c_outlier (diagnostic) b3_select b3_train analysis   (Kaggle launch 2)
  all  = all1 + all2
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import config as C

STAGES1 = ["a_check", "a_bench", "b_data", "b_train", "b_eval", "b_sweep", "c_prep", "c1", "c_eval", "c5_bench",
           "analysis"]
STAGES2 = ["c5_bench", "c_outlier", "b3_select", "b3_train", "analysis"]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_default))
    tmp.replace(path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, default=_default) + "\n")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


class Ctx:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.smoke = args.smoke
        if self.smoke:
            from .tests.smoke import make_data_root
            self.root = make_data_root(self.out / "_smoke_data")
            self.device = torch.device("cpu")
        else:
            self.root = Path(args.data_root)
            self.device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
        self.cache_dir = self.out / "_cache"
        self._c_model = None
        self.write_environment()

    def p(self, *parts):
        path = self.out.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def exists(self, *parts):
        return self.out.joinpath(*parts).exists() and not self.args.force

    def lock(self):
        f = self.root / "data" / "local_source_revisions.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def write_environment(self):
        env_p = self.out / "environment.json"
        env = json.loads(env_p.read_text()) if env_p.exists() else {}
        import transformers
        env.update({"torch": torch.__version__, "transformers": transformers.__version__,
                    "python": platform.python_version(), "seed": C.SEED, "smoke": self.smoke,
                    "device": str(self.device)})
        try:
            import huggingface_hub
            env["huggingface_hub"] = huggingface_hub.__version__
        except Exception:   # noqa: BLE001
            pass
        if torch.cuda.is_available():
            env.update(cuda_device=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                       cuda_capability=list(torch.cuda.get_device_capability(0)),
                       cudnn=torch.backends.cudnn.version())
        write_json(env_p, env)
        write_json(self.out / "config.json", C.snapshot())
        lk = self.root / "data" / "local_source_revisions.json"
        if lk.exists():
            shutil.copy(lk, self.out / "local_source_revisions.json")

    def update_env(self, **kw):
        env_p = self.out / "environment.json"
        env = json.loads(env_p.read_text())
        env.update(kw)
        write_json(env_p, env)

    # ------------------------------------------------------------------ Part B helpers
    def cells(self, split):
        from .mqar_data import frozen_cells
        per = C.B_TEST_PER_CELL if split == "test" else (64 if self.smoke else None)
        return frozen_cells(self.root, split, per)

    def stream_path(self, k, regime, seed):
        return self.cache_dir / "streams" / f"train_K{k}_{regime}_s{seed}.npz"

    # ------------------------------------------------------------------ Part C model
    def c_model(self):
        if self._c_model is None:
            if self.smoke:
                from .tests.smoke import make_kv_model
                model, tok = make_kv_model()
                rev = "smoke-random-init"
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                rev = self.lock().get("revisions", {}).get("model_target")
                tok = AutoTokenizer.from_pretrained(C.C_MODEL_ID, revision=rev, use_fast=True)
                model = AutoModelForCausalLM.from_pretrained(C.C_MODEL_ID, revision=rev, dtype=torch.float16,
                                                             attn_implementation=C.C_ATTN_IMPL)
                model.to(self.device).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
            self.update_env(partC_model_id=C.C_MODEL_ID, partC_model_revision=rev,
                            partC_tokenizer=type(tok).__name__, partC_dtype=str(next(model.parameters()).dtype),
                            partC_attn_implementation=getattr(model.config, "_attn_implementation", None))
            self._c_model = (model, tok)
        return self._c_model


# ====================================================================== Part A
def stage_a_check(ctx):
    if ctx.exists("partA", "correctness.jsonl"):
        return
    from . import partA
    dev = ctx.device
    write_json(ctx.p("partA", "tensors_spec.json"), {
        "B": C.A_B, "H": C.A_H, "d": C.A_DH, "lengths": C.A_LENGTHS, "dtypes": C.A_DTYPES,
        "generation": "torch.randn on CPU, Generator seed = 6304 + L, order q, k, v, dO; cast to dtype",
        "reference": "dense causal attention in FP32, evaluated in blocks of 1024 query rows",
        "fp64_reference_up_to_L": C.A_FP64_MAX_L})
    write_json(ctx.p("partA", "causality.json"), partA.causality(dev))
    write_json(ctx.p("partA", "edge_cases.json"), partA.edge_cases(dev))
    write_json(ctx.p("partA", "intermediate_storage.json"), partA.storage_table())
    write_json(ctx.p("partA", "sdpa_backends.json"), partA.sdpa_backend_probe(dev))
    rows = partA.tile_sweep(dev)
    ctx.p("partA", "tile_sweep.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = partA.correctness(dev)
    ctx.p("partA", "correctness.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def stage_a_bench(ctx):
    if ctx.exists("partA", "bench_done.json"):
        return
    from . import partA
    path = ctx.p("partA", "bench.jsonl")
    done = {r["key"] for r in read_jsonl(path)}
    partA.bench(ctx.device, done=done, sink=lambda r: append_jsonl(path, [r]))
    write_json(ctx.p("partA", "bench_done.json"), {"rows": len(read_jsonl(path))})


# ====================================================================== Part B
def _b_stream_specs():
    specs = {(regime, k) for _, regime, k in C.B_RUNS} | {(C.B3_REGIME, C.B3_K)}
    return sorted((k, regime, s) for regime, k in specs for s in C.B_SEEDS)


def stage_b_data(ctx):
    from . import mqar_data as D
    if not ctx.exists("partB", "generator_checks.json"):
        write_json(ctx.p("partB", "generator_checks.json"), D.generator_checks(ctx.root, 16 if ctx.smoke else 256))
    workers = 1 if ctx.smoke else max(1, (os.cpu_count() or 2))
    streams = {}
    for k, regime, seed in _b_stream_specs():
        t0 = time.perf_counter()
        p = D.build_stream(ctx.root, k, regime, seed, ctx.stream_path(k, regime, seed), workers=workers)
        st = D.stream_start(seed)
        streams[p.name] = {"K": k, "regime": regime, "seed": seed, "split": "train",
                           "generator_index_range": [st, st + C.B_STREAM_LEN], "sha256": D.sha256(p)}
        print(f"  stream {p.name} ready ({time.perf_counter() - t0:.0f}s)", flush=True)
    files = {}
    for sub in ("data/mqar/mqar_test.jsonl.gz", "data/mqar/mqar_development.jsonl.gz",
                "data/kv_retrieval/kv_retrieval_cases.jsonl.gz", "scripts/mqar_generator.py"):
        f = ctx.root / sub
        if f.exists():
            files[sub] = D.sha256(f)
    write_json(ctx.p("data_manifest.json"), {
        "data_repo": str(ctx.root), "file_sha256": files, "mqar_training_streams": streams,
        "mqar_stream_rule": "seed s uses train-split generator indices [(s-6304)*N, (s-6303)*N), N = 32 x 4500; "
                            "batch t of a run = sequences perm[32t:32t+32], perm = torch.randperm(N, seed=s)",
        "mqar_test": "frozen data/mqar/mqar_test.jsonl.gz, 1024 per (K, regime), file order",
        "mqar_development": "frozen data/mqar/mqar_development.jsonl.gz, 256 per (K, regime)",
        "kv_cases": "frozen data/kv_retrieval/kv_retrieval_cases.jsonl.gz (180)"})


def _b_specs():
    from .mqar_train import RunSpec
    return [RunSpec(kind, regime, k, seed) for kind, regime, k in C.B_RUNS for seed in C.B_SEEDS]


def _train(ctx, spec, dev_cells, dev_np):
    from .mqar_data import load_stream
    from .mqar_train import train_run
    out = ctx.p("partB", "runs", spec.name, "x").parent
    if (out / "train_summary.json").exists():
        return json.loads((out / "train_summary.json").read_text())
    sp = ctx.stream_path(spec.K, spec.regime, spec.seed)
    if not sp.exists():          # e.g. a later Kaggle session without the stream cache
        from .mqar_data import build_stream
        build_stream(ctx.root, spec.K, spec.regime, spec.seed, sp, workers=1 if ctx.smoke else (os.cpu_count() or 1))
    stream = load_stream(sp, ctx.device)
    t0 = time.perf_counter()
    s = train_run(spec, stream, dev_cells, dev_np, out, ctx.device)
    print(f"  trained {spec.name}: dev acc {s['final_dev_acc_trained_cell']:.3f}  "
          f"{s['ms_per_update']:.1f} ms/update  ({time.perf_counter() - t0:.0f}s)", flush=True)
    return s


def _dev(ctx):
    from .mqar_data import cell_tensors
    dev_np = ctx.cells("development")
    return {k: cell_tensors(v, ctx.device) for k, v in dev_np.items()}, dev_np


def stage_b_train(ctx):
    dev_cells, dev_np = _dev(ctx)
    for spec in _b_specs():
        _train(ctx, spec, dev_cells, dev_np)


def _eval_run(ctx, run_dir, test_cells, test_np, posthoc):
    from .mqar_train import evaluate, load_final, save_queries, summarize
    run_dir = Path(run_dir)
    if (run_dir / "test_summary.json").exists() and (not posthoc or (run_dir / "posthoc_summary.json").exists()):
        return
    model, spec = load_final(run_dir, ctx.device)
    if not (run_dir / "test_summary.json").exists():
        res = evaluate(model, test_cells)
        save_queries(run_dir / "test_queries.npz", res, test_np)
        write_json(run_dir / "test_summary.json", {"name": spec.name, "override": None, **summarize(res, test_np)})
    if posthoc:
        # POST-HOC DIAGNOSTICS on the trained dense model (not required conditions): the W=64 mask imposed at
        # test time only (isolation control) and content-selected top-k with dense score computation.
        out = {"name": spec.name, "label": "post-hoc test-time diagnostic on a trained dense model"}
        for ov in ["window_test"] + [f"topk:{k}" for k in C.B_POSTHOC_TOPK]:
            res = evaluate(model, test_cells, override=ov)
            tag = ov.replace(":", "")
            save_queries(run_dir / f"posthoc_queries_{tag}.npz", res, test_np)
            out[ov] = summarize(res, test_np)
        write_json(run_dir / "posthoc_summary.json", out)


def stage_b_eval(ctx):
    from .mqar_data import cell_tensors
    test_np = ctx.cells("test")
    test_cells = {k: cell_tensors(v, ctx.device) for k, v in test_np.items()}
    for spec in _b_specs():
        d = ctx.out / "partB" / "runs" / spec.name
        if (d / "final.pt").exists():
            _eval_run(ctx, d, test_cells, test_np, posthoc=spec.kind == "dense")
    # qualitative rule (fixed in advance): first 2 mixed/K=16 test sequences for every K=16 model
    write_json(ctx.p("partB", "qualitative_rule.json"),
               {"rule": "first 2 sequences of test cell K=16/mixed, every model trained at K=16"})


def b3_window(n_local):
    """Largest local window w with n_local*2*w*d + (H-n_local)*(d*d+d) <= linear comparator state (values)."""
    from .attention import linear_state_values
    budget = C.N_HEADS * linear_state_values()
    return (budget - (C.N_HEADS - n_local) * linear_state_values()) // (n_local * 2 * C.HEAD_DIM)


def stage_b_sweep(ctx):
    from . import partB
    hyb = [(nl, b3_window(nl)) for nl in C.B3_LOCAL_HEAD_CHOICES]
    if not ctx.exists("partB", "resources_theoretical.json"):
        rows = [partB.theoretical(k) for k in ("dense", "window", "dilated", "linear")]
        rows += [partB.theoretical("hybrid", n_local=nl, local_w=w) for nl, w in hyb]
        write_json(ctx.p("partB", "resources_theoretical.json"),
                   {"rows": rows, "param_counts": partB.param_counts(hyb),
                    "b3_state_matching": {f"l{nl}": {"local_w": w} for nl, w in hyb}})
    if not ctx.exists("partB", "reachability.json"):
        test_np = ctx.cells("test")
        rows = [partB.reachability(k, test_np) for k in ("dense", "window", "dilated", "linear")]
        rows += [partB.reachability("hybrid", test_np, nl, w) for nl, w in hyb]
        write_json(ctx.p("partB", "reachability.json"), rows)
    if not ctx.exists("partB", "inference_sweep.jsonl"):
        rows = partB.inference_sweep(ctx.device, hybrid=hyb[-1])
        ctx.p("partB", "inference_sweep.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def stage_b3_select(ctx):
    from .mqar_train import RunSpec
    pred = ctx.out / "partB" / "b3_prediction.json"
    if not pred.exists():
        if not ctx.smoke:
            raise RuntimeError("write partB/b3_prediction.json (stated prediction) before running B3")
        write_json(pred, {"prediction": "smoke placeholder", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")})
    if ctx.exists("partB", "b3_selection.json"):
        return
    dev_cells, dev_np = _dev(ctx)
    cands = []
    for nl in C.B3_LOCAL_HEAD_CHOICES:
        spec = RunSpec("hybrid", C.B3_REGIME, C.B3_K, C.B3_SELECT_SEED, n_local=nl, local_w=b3_window(nl), tag="b3")
        s = _train(ctx, spec, dev_cells, dev_np)
        cands.append({"n_local": nl, "local_w": spec.local_w, "run": spec.name,
                      "dev_acc_mixed_K16_final": s["final_dev_acc_trained_cell"], "n_params": s["n_params"]})
    best = max(cands, key=lambda c: (c["dev_acc_mixed_K16_final"], -c["n_local"]))
    write_json(ctx.p("partB", "b3_selection.json"), {
        "rule": "max final (update 4500) development accuracy on K=16/mixed at seed 6304; ties -> fewer local heads",
        "split_used": "development only", "candidates": cands, "chosen": best,
        "seed_6304_dual_role": "the chosen candidate's seed-6304 run is both the h_loc selection run and one of the "
                               "three reported seeds (6304/6305/6306); the selection looked only at development accuracy",
        "prediction_file_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(pred.stat().st_mtime))})


def stage_b3_train(ctx):
    from .mqar_data import cell_tensors
    from .mqar_model import MQARModel, n_params
    from .mqar_train import RunSpec
    sel = json.loads(ctx.p("partB", "b3_selection.json").read_text())["chosen"]
    base = n_params(MQARModel(C.B3_COMPARATOR))
    dev_cells, dev_np = _dev(ctx)
    specs = [RunSpec("hybrid", C.B3_REGIME, C.B3_K, s, n_local=sel["n_local"], local_w=sel["local_w"], tag="b3")
             for s in C.B_SEEDS]
    for spec in specs:
        s = _train(ctx, spec, dev_cells, dev_np)
        assert abs(s["n_params"] - base) <= C.B3_PARAM_TOL * base, "B3 outside the 5 % parameter band"
    test_np = ctx.cells("test")
    test_cells = {k: cell_tensors(v, ctx.device) for k, v in test_np.items()}
    for spec in specs:
        _eval_run(ctx, ctx.out / "partB" / "runs" / spec.name, test_cells, test_np, posthoc=False)
    write_json(ctx.p("partB", "b3_param_check.json"), {"comparator": C.B3_COMPARATOR, "comparator_params": base,
                                                       "b3_params": n_params(MQARModel(
                                                           "hybrid", sel["n_local"], sel["local_w"])),
                                                       "tolerance": C.B3_PARAM_TOL})


# ====================================================================== Part C
def _cases(ctx):
    from .mqar_data import read_jsonl as rj
    return rj(ctx.root / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")


def stage_c_prep(ctx):
    if ctx.exists("partC", "prompts.jsonl.gz"):
        return
    from . import kv_budget as KB
    from .kv_eval import encode_case
    model, tok = ctx.c_model()
    from .kv_eval import model_dims
    nl, nkv, hd = model_dims(model)
    ch = KB.channels(nl, nkv, hd)
    rows = []
    for case in _cases(ctx):
        e = encode_case(tok, case)
        L = e["n_context"]
        budget = KB.quant_bytes(L, 4, ch)
        e["budget_bytes"] = budget
        e["fp16_context_bytes"] = KB.fp16_bytes(L, ch)
        e["plans"] = {p: KB.evict_plan(budget, L, ch, p) for p in ("evict_sink_recent", "evict_question")}
        e["plans"]["hybrid_int2"] = KB.hybrid_plan(budget, L, ch)
        rows.append(e)
    with gzip.open(ctx.p("partC", "prompts.jsonl.gz"), "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sample = tok.apply_chat_template([{"role": "user", "content": "<USER_TEXT>"}], tokenize=False,
                                     add_generation_prompt=True)
    write_json(ctx.p("partC", "prompt_template.json"), {
        "chat_template_rendering_of_placeholder": sample, "messages": [{"role": "user", "content": "<user_text>"}],
        "add_generation_prompt": True, "system_prompt": "tokenizer default (Qwen2.5 chat template)",
        "context_suffix_split": f"context = tokens starting before '{C.C_QUESTION_MARKER}'; suffix = the rest",
        "answer_extractor": "first match of (?<!\\d)\\d{5}(?!\\d) in the greedy output (<= %d new tokens)" % C.C_MAX_NEW,
        "reference_answer": "the 5 gold code digit tokens (teacher-forced NLL and KL)"})
    write_json(ctx.p("partC", "policy_config.json"), {
        "budget": "per case: measured serialized bytes of the uniform INT4 channel-wise-K/token-wise-V cache of "
                  "the pre-question context = M_4(L)",
        "group": C.C_GROUP, "metadata_bytes_per_group": C.C_META_BYTES, "sink": C.C_SINK, "recent": C.C_RECENT,
        "question_scoring": {"shared_across_layers_and_heads": True,
                             "aggregation": "mean of FP32 softmax probabilities over suffix queries, 12 query heads,"
                                            " 28 layers; then width-%d average pooling" % C.C_POOL,
                             "deliberate_simplification": "SnapKV selects per layer and per head; here one global "
                                                          "ranking is used, so its index list is stored once",
                             "index_bytes_per_position": C.C_INDEX_BYTES, "index_lists_stored": 1},
        "sink_recent_index_bytes": C.C_SINK_RECENT_INDEX_BYTES,
        "hybrid": "8 sink + 64 recent + question-ranked FP16 positions; rest INT2 channel-K/token-V in complete "
                  "64-token groups; incomplete residual FP16; one shared int16 index list of FP16 positions",
        "generated_tokens": "INT4 layouts: appended tokens join the FP16 residual and are quantised when a 64-token "
                            "group completes; eviction / hybrid: appended tokens stay FP16",
        "development_selection": "none - every parameter is fixed by the brief or in advance; no prompt is used to "
                                 "choose any parameter",
        "evidence_spans": "used only for evaluation (retention fractions), never by a policy"})


def _prompts(ctx):
    return read_jsonl(ctx.p("partC", "prompts.jsonl.gz"))


def stage_c1(ctx):
    if ctx.exists("partC", "c1_validation.json"):
        return
    from .kv_eval import c1_validate, eos_ids
    model, tok = ctx.c_model()
    by_id = {e["id"]: e for e in _prompts(ctx)}
    recs = [c1_validate(model, tok, by_id[i], eos_ids(model, tok), ctx.device) for i in C.C_C1_CASES]
    summ = {"all_finite": all(r["full_vs_split"]["finite"] and r["evicted_edit_vs_masked_full_forward"]["finite"]
                              for r in recs),
            "all_full_retention_reproduce_generate": all(r["full_retention_reproduces_generate"] for r in recs),
            "all_argmax_agree_full_vs_split": all(r["full_vs_split"]["argmax_agree"] for r in recs),
            "max_abs_logit_diff_full_vs_split": max(r["full_vs_split"]["max_abs_logit_diff"] for r in recs),
            "max_abs_logit_diff_evicted_vs_masked": max(r["evicted_edit_vs_masked_full_forward"]["max_abs_logit_diff"]
                                                        for r in recs),
            "max_scoring_rel_err": max(r["scoring_manual_vs_sdpa_max_rel_err"] for r in recs)}
    write_json(ctx.p("partC", "c1_validation.json"), {"summary": summ, "cases": recs})
    print("  C1:", summ, flush=True)


def stage_c_eval(ctx):
    from .kv_eval import eos_ids, run_case
    if ctx.exists("partC", "c_eval_done.json"):
        return
    model, tok = ctx.c_model()
    eos = eos_ids(model, tok)
    prompts = _prompts(ctx)
    res_p, sel_p, sc_p = ctx.p("partC", "results.jsonl"), ctx.p("partC", "selections.jsonl"), \
        ctx.p("partC", "scores.jsonl")
    done = {}
    for r in read_jsonl(res_p):
        done[r["id"]] = done.get(r["id"], 0) + 1
    done = {k for k, v in done.items() if v == len(C.C_POLICIES)}
    # warm-up (not recorded): one full pass on the first prompt so CUDA/cuBLAS initialisation is not timed
    run_case(model, tok, prompts[0], eos, ctx.device)
    t0 = time.perf_counter()
    for i, e in enumerate(prompts):
        if e["id"] in done:
            continue
        rows, extra = run_case(model, tok, e, eos, ctx.device)
        sels = [{"id": r["id"], "policy": r["policy"], **r.pop("_selection")} for r in rows]
        append_jsonl(sel_p, [s for s in sels if s["kept"] or s["selected_fp16"]])
        append_jsonl(sc_p, [{"id": extra["id"], "scores_pooled": [round(x, 7) for x in extra["scores_pooled"]]}])
        append_jsonl(res_p, rows)
        if (i + 1) % 10 == 0:
            acc = {r["policy"]: r["correct"] for r in rows}
            print(f"  C eval {i + 1}/{len(prompts)} ({time.perf_counter() - t0:.0f}s) last: {acc}", flush=True)
    write_json(ctx.p("partC", "c_eval_done.json"), {"prompts": len(prompts)})


def stage_c5_bench(ctx):
    path = ctx.p("partC", "c5_codec_bench.jsonl")
    cases = (C.C_C1_CASES[0], C.C_C1_CASES[3])
    # a failed (e.g. OOM) row stays in the file as a record and the condition is attempted again
    done = {(r["case"], r["batch"]) for r in read_jsonl(path) if "layouts" in r}
    if ctx.exists("partC", "c5_done.json") and all((c, b) in done for c in cases for b in C.C_CODEC_BATCHES):
        return
    from .kv_eval import codec_bench
    model, _ = ctx.c_model()
    by_id = {e["id"]: e for e in _prompts(ctx)}
    for cid in cases:
        for b in C.C_CODEC_BATCHES:
            if (cid, b) in done:
                continue
            try:
                rec = codec_bench(model, by_id[cid], b, ctx.device)
            except RuntimeError as e:
                rec = {"case": cid, "batch": b, "status": "oom" if "out of memory" in str(e).lower() else str(e)[:300]}
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            append_jsonl(path, [rec])
            print(f"  C5 {cid} batch {b} done", flush=True)
    write_json(ctx.p("partC", "c5_done.json"), {"rows": len(read_jsonl(path))})


def stage_c_outlier(ctx):
    """DIAGNOSTIC (not a required condition, tunes nothing): K/V channel-outlier statistics on a fixed subset."""
    if ctx.exists("partC", "kv_outlier_diagnostic.json"):
        return
    from .kv_eval import kv_outlier_stats
    from .kv_policies import prefill
    from .kv_quant import G
    model, _ = ctx.c_model()
    by_id = {e["id"]: e for e in _prompts(ctx)}
    prompts = []
    for cid in C.C_OUTLIER_CASES:
        e = by_id[cid]
        L = e["n_context"]
        with torch.no_grad():
            cache, _ = prefill(model, torch.tensor([e["ids"][:L]], device=ctx.device))
        prompts.append({"id": cid, "n_context": L, "layers": kv_outlier_stats(cache, C.C_OUTLIER_BITS)})
        del cache
        print(f"  outlier diagnostic {cid} done", flush=True)
    write_json(ctx.p("partC", "kv_outlier_diagnostic.json"), {
        "label": "DIAGNOSTIC - supports or refutes the key-outlier explanation of int4_tokenwise; tunes nothing",
        "rule": "case 00 of every (length x position x distractors) cell (18 prompts), fixed before running",
        "cache": "FP16 pre-question context cache after prefill (keys post-RoPE, as stored and as quantised)",
        "bits": C.C_OUTLIER_BITS, "group": G, "channels": "per layer: n_kv_heads x head_dim channels, "
        "head-major (channel index = head * head_dim + dim)",
        "rel_err": "||decode(encode(x)) - x||_F / ||x||_F with the policy codec (trailing L mod 64 tokens FP16)",
        "group_max_over_median": "mean over complete 64-element groups of max|x| / median|x|",
        "prompts": prompts})



# ====================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="atml-pa4-datasets")
    ap.add_argument("--out", default="results/task2")
    ap.add_argument("--stages", default="all1", help="comma list, or all1 / all2 / all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny random models + synthetic data (CPU test)")
    args = ap.parse_args(argv)
    if args.smoke:
        C.apply_smoke()
        from .tests.smoke import smoke_overrides
        smoke_overrides()
    groups = {"all1": STAGES1, "all2": STAGES2, "all": STAGES1[:-1] + STAGES2[1:]}
    stages = groups.get(args.stages) or args.stages.split(",")
    ctx = Ctx(args) if any(s != "analysis" for s in stages) else None
    fns = {"a_check": stage_a_check, "a_bench": stage_a_bench, "b_data": stage_b_data, "b_train": stage_b_train,
           "b_eval": stage_b_eval, "b_sweep": stage_b_sweep, "b3_select": stage_b3_select,
           "b3_train": stage_b3_train, "c_prep": stage_c_prep, "c1": stage_c1, "c_eval": stage_c_eval,
           "c5_bench": stage_c5_bench, "c_outlier": stage_c_outlier}
    t0 = time.perf_counter()
    for s in stages:
        print(f"===== stage {s}  (t={time.perf_counter() - t0:.0f}s)", flush=True)
        if s == "analysis":
            from .analyze_task2 import analyze
            analyze(Path(args.out))
        else:
            fns[s](ctx)
    print(f"all requested stages finished in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
