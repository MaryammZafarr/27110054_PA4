"""Task 3 pipeline: resumable stages, all outputs under --out (default results/task3).

    python -m task3_speculative.run_task3 --smoke --out /tmp/t3smoke --stages all     # CPU end-to-end test
    python -m task3_speculative.run_task3 --data-root atml-pa4-datasets --out results/task3 --stages all1   # GPU, launch 1
    python -m task3_speculative.run_task3 --data-root atml-pa4-datasets --out results/task3 --stages all2   # GPU, launch 2

Every stage skips work that is already saved (per-prompt rows, per-run summaries, resume checkpoints).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path

import torch

from . import config as C
from .data import (bank_positions, chat_ids, dev_prompts, load_all, materialise_gsm8k, read_jsonl, regzip_restored,
                   score, stable_seed, template_record, write_jsonl)

STAGES1 = ["setup", "sampler_check", "sampler_exact", "banks", "costs", "spec_original", "spec_bank", "teacher_pool", "dev_bank",
           "distill", "select", "merge", "analysis"]
STAGES2 = ["student_banks", "align", "spec_distilled", "unmerged", "quality", "analysis"]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cache = self.out / "_cache"
        restored = regzip_restored(self.out)
        if restored:
            print("re-compressed restored files:", restored, flush=True)
        self._target = self._tok = self._draft = None
        self._merged = {}
        self._prompts = None
        self.write_environment()

    # ------------------------------------------------------------------ files
    def p(self, *parts):
        path = self.out.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def exists(self, *parts):
        return self.out.joinpath(*parts).exists() and not self.args.force

    def lock(self):
        f = self.root / "data" / "local_source_revisions.json"
        return json.loads(f.read_text()) if f.exists() else {"revisions": {}}

    def rev(self, key):
        return self.lock().get("revisions", {}).get(key)

    def write_environment(self):
        env_p = self.out / "environment.json"
        env = json.loads(env_p.read_text()) if env_p.exists() else {}
        import transformers
        env.update({"torch": torch.__version__, "transformers": transformers.__version__,
                    "python": platform.python_version(), "seed": C.SEED, "smoke": self.smoke,
                    "device": str(self.device), "target_id": C.TARGET_ID, "draft_id": C.DRAFT_ID,
                    "target_revision": self.rev("model_target"), "draft_revision": self.rev("model_draft"),
                    "gsm8k_revision": self.rev("gsm8k"), "attn_implementation": C.ATTN_IMPL,
                    "precision": "float16 weights; FP32 probabilities; LoRA FP32 + FP16 autocast"})
        try:
            import huggingface_hub
            env["huggingface_hub"] = huggingface_hub.__version__
        except Exception:   # noqa: BLE001
            pass
        if torch.cuda.is_available():
            env.update(cuda_device=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                       cuda_capability=list(torch.cuda.get_device_capability(0)))
        write_json(env_p, env)
        write_json(self.out / "config.json", C.snapshot())
        lk = self.root / "data" / "local_source_revisions.json"
        if lk.exists():
            shutil.copy(lk, self.out / "local_source_revisions.json")

    # ------------------------------------------------------------------ models
    def _load(self, model_id, rev):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.float16,
                                                 attn_implementation=C.ATTN_IMPL).to(self.device).eval()
        for prm in m.parameters():
            prm.requires_grad_(False)
        return m

    def tok(self):
        if self._tok is None:
            if self.smoke:
                from .tests.smoke import CharTokenizer
                self._tok = CharTokenizer()
            else:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(C.TARGET_ID, revision=self.rev("model_target"))
        return self._tok

    def draft_tok(self):
        if self.smoke:
            return self.tok()
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(C.DRAFT_ID, revision=self.rev("model_draft"))

    def target(self):
        if self._target is None:
            if self.smoke:
                from .tests.smoke import make_model
                self._target = make_model("target").to(self.device)
            else:
                self._target = self._load(C.TARGET_ID, self.rev("model_target"))
        return self._target

    def fresh_draft(self):
        """A new copy of the original 0.5B draft (students and merges always start from it)."""
        if self.smoke:
            from .tests.smoke import make_model
            return make_model("draft").to(self.device)
        return self._load(C.DRAFT_ID, self.rev("model_draft"))

    def original_draft(self):
        if self._draft is None:
            self._draft = self.fresh_draft()
        return self._draft

    def selection(self):
        return json.loads(self.p("distill", "checkpoint_selection.json").read_text())

    def merged(self, run):
        """Merged FP16 draft for a run's selected checkpoint (cached on disk under _cache, re-merged if absent)."""
        if run not in self._merged:
            from .lm import merge_lora
            path = self.cache / "merged" / f"{run}.pt"
            m = self.fresh_draft()
            if path.exists():
                m.load_state_dict(torch.load(path, map_location=self.device))
            else:
                sel = self.selection()["runs"][run]
                merge_lora(m, torch.load(self.p("distill", run, f"adapter_u{sel['chosen_update']}.pt")))
            self._merged[run] = m.eval()
        return self._merged[run]

    def free(self, keep_target=True):
        self._merged = {}
        self._draft = None
        if not keep_target:
            self._target = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ data
    def data_dir(self):
        return self.out / "data"

    def prompts(self):
        if self._prompts is None:
            pool, test = load_all(self.root, self.data_dir())
            tok = self.tok()
            for p in pool + test:
                p["ids"] = chat_ids(tok, p["text"])
            self._prompts = (pool, test)
        return self._prompts


# ====================================================================== stages
def stage_setup(ctx):
    if ctx.exists("checks", "train_test_disjoint.json"):
        return
    dd = ctx.data_dir()
    if ctx.smoke:
        from .tests.smoke import write_gsm8k
        write_gsm8k(dd)
    else:
        materialise_gsm8k(ctx.root, ctx.rev("gsm8k"), dd)
    pool, test = ctx.prompts()
    strip = lambda ps: [{k: v for k, v in p.items() if k != "ids"} | {"n_chat_ids": len(p["ids"])} for p in ps]  # noqa: E731
    write_jsonl(dd / "train_pool.jsonl", strip(pool))
    write_jsonl(dd / "test_prompts.jsonl", strip(test))
    write_json(ctx.p("prompt_template.json"), template_record(ctx.tok()))
    files = [dd / "gsm8k_train.jsonl", dd / "gsm8k_test.jsonl", ctx.root / "data" / "short_form" / "short_train.jsonl",
             ctx.root / "data" / "short_form" / "short_test.jsonl"]
    write_json(ctx.p("data_manifest.json"), {
        "files": {str(f.name): {"sha256": sha256(f), "rows": len(read_jsonl(f))} for f in files},
        "train_pool": {"math": sum(p["domain"] == "math" for p in pool), "short": sum(p["domain"] == "short" for p in pool)},
        "test": {w: sum(p["workload"] == w for p in test) for w in ("math", "familiar", "shifted")},
        "gsm8k_revision": ctx.rev("gsm8k"), "manifests": "data/public_manifests/gsm8k_{train,test}_ids.jsonl"})
    from .checks import tokenizer_agreement
    texts = list(C.TOKENIZER_CHECK) + [p["text"] for p in test[:4]] + [p["text"] for p in test[-4:]]
    write_json(ctx.p("checks", "tokenizer_agreement.json"), tokenizer_agreement(ctx.tok(), ctx.draft_tok(), texts, chat_ids))
    tid = {p["id"] for p in test}
    heads = lambda ps: sorted({p["text"].split(":")[0][:40] for p in ps if p["domain"] == "short"})  # noqa: E731
    write_json(ctx.p("checks", "setup_data_prefix_banks.json"), _setup_data_probe())
    write_json(ctx.p("checks", "train_test_disjoint.json"), {
        "id_overlap": sorted({p["id"] for p in pool} & tid),
        "text_overlap": sorted({p["text"] for p in pool} & {p["text"] for p in test}),
        "gsm8k_row_overlap": sorted({r["source_row_index"] for r in read_jsonl(dd / "gsm8k_train.jsonl")}
                                    & {r["source_row_index"] for r in read_jsonl(dd / "gsm8k_test.jsonl")}),
        "short_template_heads": {"train": heads(pool), "familiar": heads([p for p in test if p["workload"] == "familiar"]),
                                 "shifted": heads([p for p in test if p["workload"] == "shifted"])},
        "dev_prompts_are_training_prompts": True, "dev_prompts_in_test": sorted(set(dev_prompts(pool)) & tid)})


def _setup_data_probe():
    """Reproduce why scripts/setup_data.py --prefix-banks cannot run here: generate(generator=...) is rejected."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    import transformers
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1)
    m = Qwen2ForCausalLM(cfg).eval()
    try:
        m.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=2, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                   generator=torch.Generator().manual_seed(0), pad_token_id=0)
        err = None
    except Exception as e:   # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    return {"transformers": transformers.__version__, "call": "model.generate(..., generator=gen) as in "
            "scripts/setup_data.py prefix_banks()", "error": err,
            "consequence": "teacher and original_draft banks generated by task3_speculative/banks.py with the "
                           "script's prompts, seeds (6304 + 10007 j [+123]), cap 192, T=1/top-p=1 and position rule"}


def stage_sampler_check(ctx):
    from . import checks
    if not ctx.exists("checks", "markov_chi2.json"):
        t0 = time.perf_counter()
        r = checks.markov_chi2()
        r["runtime_s"] = time.perf_counter() - t0
        write_json(ctx.p("checks", "markov_chi2.json"), r)
        print(f"  Markov chi2 pass={r['pass']} " + ", ".join(f"{x['sampler']}/g{x['gamma']}: p={x['p_value']:.3g}"
                                                            for x in r["runs"]), flush=True)
    if not ctx.exists("checks", "toy_edge_cases.json"):
        write_json(ctx.p("checks", "toy_edge_cases.json"), checks.toy_edge_cases(5000 if ctx.smoke else 20000))
    _, test = ctx.prompts()
    probe = [p for p in test if p["domain"] == "math"][:2] + [p for p in test if p["domain"] == "short"][:2]
    if not ctx.exists("checks", "real_model_cache.json"):
        write_json(ctx.p("checks", "real_model_cache.json"),
                   checks.real_model_cache(ctx.target(), ctx.original_draft(), probe, ctx.device))
    if not ctx.exists("checks", "real_exactness.json"):
        t0 = time.perf_counter()
        rows = checks.real_exactness(ctx.target(), ctx.original_draft(),
                                     [p for p in test if p["domain"] == "math"][:C.REAL_EXACT_PROMPTS], ctx.device)
        write_json(ctx.p("checks", "real_exactness.json"), {"rows": rows, "runtime_s": time.perf_counter() - t0})



def stage_sampler_exact(ctx):
    """CPU only, added after launch 1: deterministic branch enumeration of the Markov-toy sampler and the
    DIAGNOSTIC extra-seed chi-square re-runs (`markov_chi2_extra_seeds.json`)."""
    from . import checks
    if not ctx.exists("checks", "markov_exact_enumeration.json"):
        t0 = time.perf_counter()
        r = checks.markov_exact_enumeration(C.MARKOV_ENUM_LENGTHS)
        r["runtime_s"] = time.perf_counter() - t0
        write_json(ctx.p("checks", "markov_exact_enumeration.json"), r)
        print(f"  exact enumeration pass={r['pass']} " + ", ".join(
            f"{x['sampler']}/g{x['gamma']}/L{x['length']}: {x['max_abs_diff']:.2e}" for x in r["runs"]), flush=True)
    if not ctx.exists("checks", "markov_chi2_extra_seeds.json") and ctx.exists("checks", "markov_chi2.json"):
        t0 = time.perf_counter()
        r = checks.markov_chi2_extra_seeds(json.loads(ctx.p("checks", "markov_chi2.json").read_text()))
        r["runtime_s"] = time.perf_counter() - t0
        write_json(ctx.p("checks", "markov_chi2_extra_seeds.json"), r)
        print(f"  DIAGNOSTIC extra seeds: {r['summary']['rejected_at_0.01']}/{r['summary']['n_seeds']} rejected, "
              f"pooled p={r['summary']['pooled']['p_value']:.3g}, KS p={r['summary']['ks_uniform_p']:.3g}", flush=True)


def _bank(ctx, bank, **kw):
    path = ctx.p("banks", f"{bank}.jsonl.gz")
    if ctx.exists("banks", f"{bank}.jsonl.gz"):
        return
    from .banks import make_bank
    _, test = ctx.prompts()
    t0 = time.perf_counter()
    recs, _ = make_bank(bank, test, ctx.device, seq_path=ctx.p("banks", f"{bank}_sequences.jsonl"), **kw)
    write_jsonl(path, recs)
    append_jsonl(ctx.p("banks", "bank_costs.jsonl"), [{"bank": bank, "records": len(recs),
                                                      "wall_s_this_session": time.perf_counter() - t0}])


def stage_banks(ctx):
    _bank(ctx, "teacher", model=ctx.target())
    _bank(ctx, "original_draft", model=ctx.original_draft())


def stage_costs(ctx):
    if ctx.exists("spec", "isolated_costs.json"):
        return
    from .bench import isolated_costs
    _, test = ctx.prompts()
    write_json(ctx.p("spec", "isolated_costs.json"),
               {"rows": isolated_costs(ctx.target(), ctx.original_draft(), test[0]["ids"], ctx.device),
                "note": "median of reps; cache cropped back to L after every timed call; CUDA synchronised"})


def _spec_blocks(ctx, name, draft, autocast=False, fixed64=True, main=True, gammas=None, reps=None, tag_sfx=""):
    from .bench import bench_block
    _, test = ctx.prompts()
    blocks = []
    if main:
        blocks.append(("main", test, C.SPEC_CAP, False))
    if fixed64:
        blocks.append(("fixed64", [p for p in test if p["domain"] == "math"][:C.FIXED64_N], C.FIXED64_CAP, True))
    for tag, prompts, cap, ign in blocks:
        path = ctx.p("spec", f"{tag}{tag_sfx}_{name}.jsonl")
        done = {(r["draft"], r["gamma"], r["rep"], r["prompt_id"]) for r in read_jsonl(path) if r["mode"] == "spec"}
        for g in (gammas or C.GAMMAS):
            for rep in (reps if reps is not None else range(C.REPS)):
                t0 = time.perf_counter()
                bench_block(ctx.target(), draft, name, prompts, g, rep, cap, ctx.device, done,
                            lambda rows: append_jsonl(path, rows),
                            lambda rows: append_jsonl(ctx.p("spec", f"rounds_{tag}{tag_sfx}_{name}.jsonl"), rows),
                            ignore_eos=ign, tag=tag + tag_sfx, draft_autocast=autocast)
                print(f"  spec {tag}{tag_sfx} {name} gamma={g} rep={rep} ({time.perf_counter() - t0:.0f}s)", flush=True)


def stage_spec_original(ctx):
    if ctx.exists("spec", "original_done.json"):
        return
    _spec_blocks(ctx, "original", ctx.original_draft())
    write_json(ctx.p("spec", "original_done.json"), {"t": time.time()})


def stage_spec_bank(ctx):
    _bank(ctx, "exact_spec_original_gamma4", target=ctx.target(), draft=ctx.original_draft())


def stage_teacher_pool(ctx):
    if ctx.exists("distill", "teacher_pool.jsonl.gz"):
        return
    from .lm import Timer, generate_batch
    pool, _ = ctx.prompts()
    timer = Timer(ctx.device)
    rows = []
    for dom in ("math", "short"):
        ps = [p for p in pool if p["domain"] == dom]
        bs = C.POOL_BATCH[dom]
        timer.start()
        jobs = [(p, k) for k in range(C.POOL_SAMPLES[dom]) for p in ps]
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            seeds = [stable_seed("PA4-T3-teacher-pool", p["id"], k) for p, k in chunk]
            outs = generate_batch(ctx.target(), [p["ids"] for p, _ in chunk], C.CAP[dom], seeds)
            for (p, k), s, o in zip(chunk, seeds, outs):
                rows.append({"source_id": p["id"], "sample_index": k, "category": dom, "rollout_seed": s,
                             "tokens": o["tokens"], "termination": o["termination"], "n": len(o["tokens"])})
        timer.lap(f"teacher_generation_{dom}")
    write_jsonl(ctx.p("distill", "teacher_pool.jsonl.gz"), rows)
    write_json(ctx.p("distill", "teacher_pool_cost.json"), {
        "wall_s": timer.t, "total_wall_s": sum(timer.t.values()), "responses": len(rows),
        "tokens": {d: sum(r["n"] for r in rows if r["category"] == d) for d in ("math", "short")},
        "eos_terminated": sum(r["termination"] == "eos" for r in rows), "batch": C.POOL_BATCH,
        "shared_by": [r for r in C.run_names() if r.startswith("offpolicy")], "samples_per_prompt": C.POOL_SAMPLES,
        "distinct_sequences_short": len({(r["source_id"],) + tuple(r["tokens"]) for r in rows if r["category"] == "short"}),
        "note": "POOL_SAMPLES distinct teacher draws per pool prompt (seed = stable_seed(pool, id, k)); per-row seeded "
                "sampling in left-padded batches; the v-th off-policy visit of a prompt uses sample v mod K"})


def stage_dev_bank(ctx):
    if ctx.exists("data", "dev_bank.jsonl.gz"):
        return
    from .lm import generate_batch
    pool, _ = ctx.prompts()
    by = {p["id"]: p for p in pool}
    ids = dev_prompts(pool)
    recs = []
    for dom in ("math", "short"):
        ps = [by[i] for i in ids if by[i]["domain"] == dom]
        seeds = [stable_seed("PA4-T3-dev", p["id"]) for p in ps]
        outs = generate_batch(ctx.target(), [p["ids"] for p in ps], C.CAP[dom], seeds)
        for p, s, o in zip(ps, seeds, outs):
            for pos in bank_positions(p["id"], "dev", len(o["tokens"]), C.DEV_BINS):
                recs.append({"prompt_id": p["id"], "domain": dom, "workload": p["workload"], "bank": "dev",
                             "position": pos, "response_prefix_token_ids": o["tokens"][:pos - 1],
                             "source_length": len(o["tokens"]), "source_generation_seed": s})
    write_jsonl(ctx.p("data", "dev_bank.jsonl.gz"), recs)
    write_json(ctx.p("data", "dev_bank_manifest.json"), {
        "prompt_ids": ids, "rule": f"random.Random('PA4-T3-dev:{C.SEED}').sample per category: {C.DEV_N}",
        "rollout_seeds": "stable_seed('PA4-T3-dev', prompt_id) (disjoint from teacher-pool seeds)",
        "positions": "setup_data rule with bins " + str(C.DEV_BINS), "records": len(recs), "cap": C.CAP,
        "source": "training-pool prompts only (never held-out test prompts)", "template": "prompt_template.json"})


def stage_distill(ctx):
    from .distill import Run
    pool, _ = ctx.prompts()
    pids = {p["id"]: p["ids"] for p in pool}
    tpool = {(r["source_id"], r["sample_index"]): r for r in read_jsonl(ctx.p("distill", "teacher_pool.jsonl.gz"))}
    for run in C.run_names():
        if ctx.exists("distill", run, "train_summary.json"):
            continue
        method, seed = run.split("_s")[0], int(run.split("_s")[1])
        t0 = time.perf_counter()
        student = ctx.fresh_draft()
        summ = Run(ctx.p("distill", run), method, seed, ctx.target(), student, pool, pids, tpool, ctx.device).train()
        print(f"  distilled {run}: {summ['updates']} updates, scored {summ['scored_tokens_math']}+"
              f"{summ['scored_tokens_short']}, skipped {summ['skipped_updates']} ({time.perf_counter() - t0:.0f}s)",
              flush=True)
        del student
        ctx.free()


def stage_select(ctx):
    if ctx.exists("distill", "checkpoint_selection.json"):
        return
    from .align import group_by_prompt, metrics, position_logprobs
    from .lm import add_lora, load_lora_state
    pool, _ = ctx.prompts()
    pids = {p["id"]: p["ids"] for p in pool}
    groups = group_by_prompt(read_jsonl(ctx.p("data", "dev_bank.jsonl.gz")))
    teacher_lp = {k: position_logprobs(ctx.target(), pids[k[1]], recs).cpu() for k, recs in groups.items()}
    out = {"rule": C.SELECTION_RULE, "definition": f"fixed rule: the final checkpoint (update {C.n_updates()}) of "
           "every method/seed; the token-weighted development forward KL(p_T || q) of the saved intermediate "
           "checkpoints is logged as a diagnostic only and selects nothing",
           "dev_bank": "data/dev_bank.jsonl.gz (training-pool prompts only)", "candidates": list(C.candidate_updates()),
           "runs": {}}
    for run in C.run_names():
        student = ctx.fresh_draft()
        add_lora(student, 0)
        rows = []
        for u in C.candidate_updates():
            load_lora_state(student, torch.load(ctx.p("distill", run, f"adapter_u{u}.pt")))
            student.eval()
            tot, n = 0.0, 0
            for k, recs in groups.items():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=ctx.device.type == "cuda"):
                    lq = position_logprobs(student, pids[k[1]], recs)
                m = metrics(teacher_lp[k].to(lq.device), lq)
                tot += float(m["fkl"].sum())
                n += len(recs)
            rows.append({"update": u, "dev_fkl": tot / n, "dev_positions": n})
        final = next(r for r in rows if r["update"] == C.n_updates())
        out["runs"][run] = {"candidates": rows, "chosen_update": final["update"], "chosen_dev_fkl": final["dev_fkl"],
                            "dev_fkl_diagnostic_only": True}
        del student
        ctx.free()
    write_json(ctx.p("distill", "checkpoint_selection.json"), out)


def stage_merge(ctx):
    if ctx.exists("checks", "merge_check.json"):
        return
    from .checks import merge_error
    from .lm import Timer, add_lora, load_lora_state, merge_lora
    _, test = ctx.prompts()
    probe = [p for p in test if p["domain"] == "math"][:C.MERGE_CHECK_PROMPTS // 2] + \
            [p for p in test if p["domain"] == "short"][:C.MERGE_CHECK_PROMPTS // 2]
    sel = ctx.selection()
    res = {"prompts": [p["id"] for p in probe], "runs": {}}
    for run in C.run_names():
        u = sel["runs"][run]["chosen_update"]
        state = torch.load(ctx.p("distill", run, f"adapter_u{u}.pt"))
        timer = Timer(ctx.device)
        timer.start()
        merged = ctx.fresh_draft()
        timer.lap("load_fresh_backbone")
        n = merge_lora(merged, state)
        timer.lap("merge")
        if not ctx.smoke:
            path = ctx.cache / "merged" / f"{run}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(merged.state_dict(), path)
            timer.lap("save_merged")
        unmerged = ctx.fresh_draft()
        add_lora(unmerged, 0)
        load_lora_state(unmerged, state)
        res["runs"][run] = {"checkpoint_update": u, "merged_matrices": n, "cost_s": timer.t,
                            "rows": merge_error(unmerged.eval(), merged.eval(), probe)}
        res["runs"][run]["max_abs_logit_diff"] = max(r["max_abs_logit_diff"] for r in res["runs"][run]["rows"])
        del merged, unmerged
        ctx.free()
    write_json(ctx.p("checks", "merge_check.json"), res)


def stage_student_banks(ctx):
    sel = ctx.selection()
    for run in C.run_names():
        u = sel["runs"][run]["chosen_update"]
        _bank(ctx, f"student_{run}", model=ctx.merged(run), producing_checkpoint=f"{run}@update{u} (merged FP16)")
        ctx.free()


def stage_align(ctx):
    if ctx.exists("align", "align_done.json"):
        return
    from .align import evaluate_bank
    _, test = ctx.prompts()
    pids = {p["id"]: p["ids"] for p in test}
    banks = ["teacher", "original_draft", "exact_spec_original_gamma4"] + [f"student_{r}" for r in C.run_names()]
    path = ctx.p("align", "metrics.jsonl")
    done = {r["bank"] for r in read_jsonl(path)}
    drafts = {"original": ctx.original_draft(), **{r: ctx.merged(r) for r in C.run_names()}}
    for b in banks:
        if b in done:
            continue
        t0 = time.perf_counter()
        rows = evaluate_bank(ctx.target(), drafts, read_jsonl(ctx.p("banks", f"{b}.jsonl.gz")), pids)
        append_jsonl(path, rows)
        print(f"  align {b}: {len(rows)} rows ({time.perf_counter() - t0:.0f}s)", flush=True)
    write_json(ctx.p("align", "align_done.json"), {"banks": banks, "drafts": list(drafts)})


def stage_spec_distilled(ctx):
    for run in C.run_names():
        if ctx.exists("spec", f"{run}_done.json"):
            continue
        _spec_blocks(ctx, run, ctx.merged(run))
        write_json(ctx.p("spec", f"{run}_done.json"), {"t": time.time()})
        ctx.free()


def stage_unmerged(ctx):
    if ctx.exists("spec", "unmerged_timing.json"):
        return
    from .bench import isolated_costs
    from .lm import add_lora, load_lora_state
    run = C.run_names()[0]
    u = ctx.selection()["runs"][run]["chosen_update"]
    m = ctx.fresh_draft()
    add_lora(m, 0)
    load_lora_state(m, torch.load(ctx.p("distill", run, f"adapter_u{u}.pt")))
    m.eval()
    _spec_blocks(ctx, f"{run}_unmerged", m, autocast=True, main=False, reps=[0])
    _, test = ctx.prompts()
    write_json(ctx.p("spec", "unmerged_timing.json"), {
        "run": run, "checkpoint_update": u, "blocks": "fixed64, rep 0, gamma 2 and 4 (paired with the merged run's "
        "fixed64 rep 0: same prompts and seeds)",
        "isolated_unmerged": isolated_costs(ctx.target(), m, test[0]["ids"], ctx.device, draft_autocast=True),
        "isolated_merged": isolated_costs(ctx.target(), ctx.merged(run), test[0]["ids"], ctx.device)})


def stage_quality(ctx):
    if ctx.exists("quality", "quality_done.json"):
        return
    from .quality import evaluate
    _, test = ctx.prompts()
    path = ctx.p("quality", "standalone.jsonl")
    done = {(r["model"], r["rep"], r["prompt_id"]) for r in read_jsonl(path)}
    models = [("target", ctx.target), ("original", ctx.original_draft)] + \
             [(r, (lambda r=r: ctx.merged(r))) for r in C.run_names()]
    for name, fn in models:
        for rep in range(C.REPS):
            t0 = time.perf_counter()
            evaluate(fn(), name, test, ctx.tok(), score, rep, done, lambda rows: append_jsonl(path, rows))
            print(f"  quality {name} rep {rep} ({time.perf_counter() - t0:.0f}s)", flush=True)
        if name != "target":
            ctx.free()
    write_json(ctx.p("quality", "quality_done.json"), {"models": [m for m, _ in models]})


def stage_analysis(ctx):
    from .analyze_task3 import analyse
    analyse(ctx.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="atml-pa4-datasets")
    ap.add_argument("--out", default="results/task3")
    ap.add_argument("--stages", default="all1")
    ap.add_argument("--smoke", action="store_true", help="tiny random models + synthetic data (CPU test)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        C.apply_smoke()
    groups = {"all1": STAGES1, "all2": STAGES2, "all": STAGES1[:-1] + STAGES2}
    stages = groups.get(args.stages) or args.stages.split(",")
    fns = {k[6:]: v for k, v in globals().items() if k.startswith("stage_")}
    ctx = Ctx(args)
    t0 = time.perf_counter()
    for s in stages:
        print(f"===== stage {s}  (t={time.perf_counter() - t0:.0f}s)", flush=True)
        ts = time.perf_counter()
        try:
            fns[s](ctx)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        append_jsonl(ctx.p("stage_times.jsonl"), [{"stage": s, "seconds": time.perf_counter() - ts,
                                                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}])
    print(f"all requested stages finished in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
