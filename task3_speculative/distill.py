"""Forward-KL policy distillation of LoRA adapters on the 0.5B student (off-policy and on-policy).

Loss per optimizer update: sum over the update's supervised response positions h of
KL(p_T(.|h) || q_phi(.|h)) over the full vocabulary, divided by the number of supervised positions in that
update (256, the last update shorter). The sampled token is never used as a hard target.

Prompt schedule [I2]: per-category seeded permutations, cycled; the next presentation comes from the category
with the smaller completed fraction of its quota. Off-policy responses come from the frozen teacher pool, which
holds POOL_SAMPLES[cat] distinct teacher samples per prompt; the v-th visit of a prompt uses sample v mod K. Updates hold exactly 256 scored tokens [I3]: a response that
crosses an update boundary is split, its teacher log-probs are cached and the remaining positions are scored
again by the student after the step. A response that would exceed its category quota is truncated and flagged.

Resumption: every CKPT_EVERY updates (and at candidate updates) `resume.pt` stores adapters, optimizer and
GradScaler state, counters, schedule positions, cumulative costs and any partially scored presentation; logs
written after that point are discarded on resume.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from . import config as C
from .data import category_orders, next_category, read_jsonl, stable_seed, write_jsonl
from .lm import HFLM, Timer, add_lora, generate_one, lora_state, load_lora_state, make_gen, param_counts


def update_size(u, total):
    return min(C.TOKENS_PER_UPDATE, total - C.TOKENS_PER_UPDATE * u)


def _logits(model, ids, n, amp):
    x = torch.tensor([ids], device=next(model.parameters()).device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        out = model(input_ids=x, use_cache=False, logits_to_keep=n)
    return out.logits[0].float()


def kl_rows(t_logp, s_logits):
    """Per-position forward KL(p_T || q) from teacher log-probs and student logits (FP32)."""
    s_logp = torch.log_softmax(s_logits / C.TEMPERATURE, -1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(-1)


class Run:
    def __init__(self, out_dir, method, seed, teacher, student, pool, prompt_ids, teacher_pool, device, log=print):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.method, self.seed = method, seed
        self.teacher, self.student = teacher, student
        self.pool = {p["id"]: p for p in pool}
        self.prompt_ids = prompt_ids                 # id -> chat token ids
        self.teacher_pool = teacher_pool             # id -> pool record (off-policy only)
        self.device = device
        self.amp = device.type == "cuda"
        self.log = log
        self.total = sum(C.QUOTA.values())
        self.n_updates = C.n_updates(self.total)
        self.candidates = set(C.candidate_updates())

    # ------------------------------------------------------------------ state
    def _fresh_state(self):
        return dict(update=0, tok_in_update=0, scored={"math": 0, "short": 0}, cursor={"math": 0, "short": 0},
                    presentation=0, partial=None, cost={}, skipped=0, nonfinite=0, wall_s=0.0, resumes=0)

    def _save(self, st, opt, scaler):
        torch.save({"state": st, "lora": lora_state(self.student), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict()}, self.dir / "resume.tmp")
        (self.dir / "resume.tmp").replace(self.dir / "resume.pt")

    def _truncate_logs(self, st):
        tl = [r for r in read_jsonl(self.dir / "train_log.jsonl") if r["update"] <= st["update"]]
        write_jsonl(self.dir / "train_log.jsonl", tl)
        last = st["partial"]["presentation"] if st["partial"] is not None else st["presentation"]
        pr = [r for r in read_jsonl(self.dir / "presentations.jsonl") if r["presentation"] < last]
        write_jsonl(self.dir / "presentations.jsonl", pr)

    # ------------------------------------------------------------------ presentation
    def _response(self, st, pid, cat, timer, visit):
        if self.method == "offpolicy":
            rec = self.teacher_pool[(pid, visit % C.POOL_SAMPLES[cat])]
            return list(rec["tokens"]), rec["termination"], rec["rollout_seed"], None
        seed = stable_seed("PA4-T3-onpolicy", self.seed, st["presentation"])
        self.student.eval()
        timer.start()
        g = generate_one(HFLM(self.student, autocast=self.amp), self.prompt_ids[pid], C.CAP[cat],
                         make_gen(seed, self.device))
        timer.lap("student_rollout")
        return g["tokens"], g["termination"], seed, st["update"]

    def train(self):
        done_p = self.dir / "train_summary.json"
        if done_p.exists():
            return json.loads(done_p.read_text())
        params = add_lora(self.student, self.seed)
        opt = torch.optim.AdamW(params, lr=C.LR, weight_decay=C.WEIGHT_DECAY, betas=C.ADAM_BETAS, eps=C.ADAM_EPS)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        orders = category_orders(list(self.pool.values()), self.seed)
        st = self._fresh_state()
        if (self.dir / "resume.pt").exists():
            ck = torch.load(self.dir / "resume.pt", map_location="cpu", weights_only=False)
            st = ck["state"]
            load_lora_state(self.student, ck["lora"])
            opt.load_state_dict(ck["opt"])
            scaler.load_state_dict(ck["scaler"])
            st["resumes"] += 1
            self._truncate_logs(st)
            self.log(f"  {self.dir.name}: resumed at update {st['update']}, presentation {st['presentation']}")
        else:
            torch.save(lora_state(self.student), self.dir / "adapter_u0.pt")
            for f in ("train_log.jsonl", "presentations.jsonl"):
                (self.dir / f).unlink(missing_ok=True)
        (self.dir / "param_counts.json").write_text(json.dumps(param_counts(self.student), indent=1))
        timer = Timer(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_wall = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        kl_sum = 0.0
        while True:
            if st["partial"] is not None:                      # resumed in the middle of a presentation
                rec, s = st["partial"], st["partial"]["offset"]
            else:
                cat = next_category(st["scored"])
                if cat is None:
                    break
                c = st["cursor"][cat]
                pid, visit = orders[cat][c % len(orders[cat])], c // len(orders[cat])
                st["cursor"][cat] += 1
                toks, term, rseed, ck_u = self._response(st, pid, cat, timer, visit)
                n = min(len(toks), C.QUOTA[cat] - st["scored"][cat])
                rec = dict(presentation=st["presentation"], category=cat, source_id=pid, visit=visit, rollout_seed=rseed,
                           response_ids=toks, n_generated=len(toks), termination=term, n_scored=n,
                           quota_truncated=n < len(toks), rollout_checkpoint_update=ck_u, first_update=st["update"])
                st["presentation"] += 1
                st["scored"][cat] += n
                s = 0
            n = rec["n_scored"]
            ids = self.prompt_ids[rec["source_id"]] + rec["response_ids"][: n - 1]
            timer.start()
            with torch.no_grad():
                t_logp = torch.log_softmax(_logits(self.teacher, ids, n, False) / C.TEMPERATURE, -1)
            timer.lap("teacher_score")
            written = False
            while s < n:
                U = update_size(st["update"], self.total)
                m = min(n - s, U - st["tok_in_update"])
                self.student.train()
                timer.start()
                kl = kl_rows(t_logp[s:s + m], _logits(self.student, ids, n, self.amp)[s:s + m])
                scaler.scale(kl.sum() / U).backward()
                kl_sum += float(kl.detach().sum())
                timer.lap("student_fwd_bwd")
                st["tok_in_update"] += m
                s += m
                if st["tok_in_update"] < U:
                    continue
                # ------------------------------------------------ optimizer update (exactly U scored tokens)
                scale0 = scaler.get_scale() if self.amp else 1.0
                scaler.unscale_(opt)                           # unscale before clipping
                gn = float(torch.nn.utils.clip_grad_norm_(params, C.CLIP))
                scaler.step(opt)
                scaler.update()
                skipped = bool(self.amp and scaler.get_scale() < scale0)
                opt.zero_grad(set_to_none=True)
                timer.lap("optimizer_step")
                st["update"] += 1
                st["skipped"] += int(skipped)
                st["nonfinite"] += int(not torch.isfinite(torch.tensor(gn)))
                st["tok_in_update"] = 0
                cost = {k: st["cost"].get(k, 0.0) + timer.t.get(k, 0.0) for k in set(st["cost"]) | set(timer.t)}
                row = dict(update=st["update"], n_tokens=U, loss_kl_per_token=kl_sum / U, lr=C.LR, grad_norm=gn,
                           skipped=skipped, grad_scale=scaler.get_scale() if self.amp else 1.0,
                           scored_math=st["scored"]["math"], scored_short=st["scored"]["short"],
                           presentations=st["presentation"], wall_s=st["wall_s"] + time.perf_counter() - t_wall,
                           cost_s=cost)
                with open(self.dir / "train_log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                kl_sum = 0.0
                if st["update"] in self.candidates:
                    torch.save(lora_state(self.student), self.dir / f"adapter_u{st['update']}.pt")
                if st["update"] % C.CKPT_EVERY == 0 or st["update"] in self.candidates:
                    if s >= n:                                 # presentation complete: log it before saving
                        self._write_presentation(rec)
                        written = True
                    st["partial"] = dict(rec, offset=s) if s < n else None
                    st["cost"], st["wall_s"] = cost, row["wall_s"]
                    timer.t = {}
                    t_wall = time.perf_counter()
                    self._save(st, opt, scaler)
            if not written:
                self._write_presentation(rec)
            st["partial"] = None
        for k, v in timer.t.items():
            st["cost"][k] = st["cost"].get(k, 0.0) + v
        st["wall_s"] += time.perf_counter() - t_wall
        torch.save(lora_state(self.student), self.dir / "adapter_final.pt")
        pres = read_jsonl(self.dir / "presentations.jsonl")
        summ = dict(method=self.method, seed=self.seed, updates=st["update"], planned_updates=self.n_updates,
                    skipped_updates=st["skipped"], nonfinite_grad_updates=st["nonfinite"],
                    scored_tokens_math=st["scored"]["math"], scored_tokens_short=st["scored"]["short"],
                    presentations=len(pres), quota_truncated=sum(p["quota_truncated"] for p in pres),
                    eos_terminated=sum(p["termination"] == "eos" for p in pres),
                    mean_generated_len={c: _mean([p["n_generated"] for p in pres if p["category"] == c])
                                        for c in ("math", "short")},
                    cost_s=st["cost"], wall_s=st["wall_s"], resumes=st["resumes"],
                    peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20 if self.device.type == "cuda" else None,
                    precision={"backbone": str(next(p for n, p in self.student.named_parameters()
                                                    if not n.endswith((".A", ".B"))).dtype),
                               "adapters": "torch.float32", "optimizer_state": "torch.float32",
                               "autocast": "float16" if self.amp else "off (CPU smoke)",
                               "grad_scaler": "dynamic" if self.amp else "off"},
                    candidate_updates=sorted(self.candidates))
        done_p.write_text(json.dumps(summ, indent=1))
        return summ

    def _write_presentation(self, rec):
        r = {k: v for k, v in rec.items() if k != "offset"}
        with open(self.dir / "presentations.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")


def _mean(xs):
    return sum(xs) / len(xs) if xs else None
