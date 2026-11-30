"""Fixed-protocol MQAR training (resumable) and per-query evaluation.

Protocol (config.py): AdamW(8e-4, wd 0.01), batch 32, 4,500 updates, 200 linear warm-up updates then linear
decay to 15 % of peak, global-norm clipping 1.0, development evaluation + checkpoint at 500/1000/1500/2000/
3000/4500. `last.pt` (model + optimizer + step) is rewritten at every checkpoint so a killed run resumes
there; batches are a fixed function of (seed, step), so a resumed run sees exactly the same data.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .mqar_model import MQARModel, mqar_loss, n_params


@dataclass
class RunSpec:
    kind: str                 # dense | window | dilated | linear | hybrid
    regime: str               # training regime
    K: int
    seed: int
    n_local: int | None = None
    local_w: int | None = None
    tag: str = ""

    @property
    def name(self):
        base = f"{self.kind}_{self.regime}_K{self.K}"
        if self.kind == "hybrid":
            base = f"{self.tag or 'b3'}_hybrid_l{self.n_local}w{self.local_w}_{self.regime}_K{self.K}"
        return f"{base}_s{self.seed}"

    def make_model(self):
        return MQARModel(self.kind, n_local=self.n_local, local_w=self.local_w)


def lr_at(step):
    """Learning rate for update number step+1 (1-based)."""
    s = step + 1
    if s <= C.B_WARMUP:
        return C.B_LR * s / C.B_WARMUP
    frac = (s - C.B_WARMUP) / max(1, C.B_UPDATES - C.B_WARMUP)
    return C.B_LR * (1.0 - (1.0 - C.B_FINAL_LR_FRAC) * frac)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _truncate_log(path, max_step):
    if not path.exists():
        return
    keep = [l for l in path.read_text().splitlines() if l.strip() and json.loads(l)["step"] <= max_step]
    path.write_text("".join(l + "\n" for l in keep))


@torch.no_grad()
def evaluate(model, cells, override=None, batch=512):
    """Per-query predictions for every (K, regime) cell. Returns {cell_key: dict of numpy arrays}."""
    model.eval()
    out = {}
    for key, d in cells.items():
        preds, nlls = [], []
        for s in range(0, d["tokens"].shape[0], batch):
            logits = model.query_logits(d["tokens"][s:s + batch], d["qpos"][s:s + batch], override).float()
            target = d["answers"][s:s + batch] - C.VALUE_LO
            lp = torch.log_softmax(logits, -1)
            preds.append(logits.argmax(-1).cpu())
            nlls.append(-lp.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu())
        pred = torch.cat(preds).numpy() + C.VALUE_LO
        out[key] = {"pred": pred, "correct": pred == d["answers"].cpu().numpy(), "nll": torch.cat(nlls).numpy()}
    model.train()
    return out


def summarize(res, cells_np):
    """Cell / regime / distance-bin accuracies from `evaluate` output (cells_np holds dist arrays)."""
    s = {}
    for (k, regime), r in res.items():
        dist = cells_np[(k, regime)]["dist"]
        rec = {"acc": float(r["correct"].mean()), "nll": float(r["nll"].mean()), "n_queries": int(r["correct"].size)}
        for a, b in C.B_DIST_BINS:
            m = (dist >= a) & (dist < b)
            rec[f"acc_bin_{a}_{b}"] = float(r["correct"][m].mean()) if m.any() else None
            rec[f"n_bin_{a}_{b}"] = int(m.sum())
        s[f"K{k}/{regime}"] = rec
    return s


def save_queries(path, res, cells_np):
    cols = {c: [] for c in ("K", "regime", "seq", "qpos", "src", "dist", "answer", "pred", "correct", "nll")}
    for (k, regime), r in res.items():
        d = cells_np[(k, regime)]
        n, kk = r["pred"].shape
        cols["K"].append(np.full(n * kk, k, np.int8))
        cols["regime"].append(np.full(n * kk, C.B_REGIMES.index(regime), np.int8))
        cols["seq"].append(np.repeat(np.arange(n, dtype=np.int16), kk))
        for c, src in (("qpos", "qpos"), ("src", "src"), ("dist", "dist"), ("answer", "answers")):
            cols[c].append(d[src].reshape(-1).astype(np.int16))
        cols["pred"].append(r["pred"].reshape(-1).astype(np.int16))
        cols["correct"].append(r["correct"].reshape(-1))
        cols["nll"].append(r["nll"].reshape(-1).astype(np.float32))
    np.savez_compressed(path, **{c: np.concatenate(v) for c, v in cols.items()}, regime_names=np.array(C.B_REGIMES))


def train_run(spec: RunSpec, stream, dev_cells, dev_np, out_dir, device):
    """Train one model under the fixed protocol. Skips if already finished; resumes from last.pt."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train_summary.json").exists() and (out / "final.pt").exists():
        return json.loads((out / "train_summary.json").read_text())
    torch.manual_seed(spec.seed)
    model = spec.make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.B_LR, weight_decay=C.B_WD)
    gen = torch.Generator().manual_seed(spec.seed)
    perm = torch.randperm(stream["tokens"].shape[0], generator=gen).to(device)
    step, train_time, nonfinite, resumed_from = 0, 0.0, 0, None
    log_p, dev_p = out / "train_log.jsonl", out / "dev_curve.jsonl"
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, train_time, nonfinite = ck["step"], ck["train_time_s"], ck["nonfinite"]
        resumed_from = step
        _truncate_log(log_p, step)
        _truncate_log(dev_p, step)
    else:
        for p in (log_p, dev_p):
            p.unlink(missing_ok=True)
    (out / "spec.json").write_text(json.dumps({**asdict(spec), "name": spec.name, "n_params": n_params(model),
                                               "stream_start_index": stream["start"]}, indent=1))
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model.train()
    win_loss, win_acc, win_n = 0.0, 0.0, 0
    _sync(device)
    t_mark = time.perf_counter()
    while step < C.B_UPDATES:
        idx = perm[step * C.B_BATCH:(step + 1) * C.B_BATCH]
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss, acc = mqar_loss(model, stream["tokens"][idx], stream["qpos"][idx], stream["answers"][idx])
        if not torch.isfinite(loss):
            nonfinite += 1
            opt.zero_grad(set_to_none=True)
            step += 1
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), C.B_CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        win_loss += float(loss.detach())
        win_acc += float(acc)
        win_n += 1
        if step % C.B_LOG_EVERY == 0 or step in C.B_CKPT_STEPS:
            _sync(device)
            now = time.perf_counter()
            train_time += now - t_mark
            _append(log_p, {"step": step, "loss": win_loss / max(win_n, 1), "train_acc": win_acc / max(win_n, 1),
                            "lr": lr_at(step - 1), "grad_norm": float(gnorm), "train_time_s": train_time})
            win_loss, win_acc, win_n = 0.0, 0.0, 0
            if step in C.B_CKPT_STEPS:
                dres = evaluate(model, dev_cells)
                _append(dev_p, {"step": step, **summarize(dres, dev_np)})
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                            "train_time_s": train_time, "nonfinite": nonfinite}, out / "last.pt")
            _sync(device)
            t_mark = time.perf_counter()
    torch.save({"model": model.state_dict(), "spec": asdict(spec), "step": step}, out / "final.pt")
    final_dev = json.loads(dev_p.read_text().splitlines()[-1])
    trained = final_dev[f"K{spec.K}/{spec.regime}"]["acc"]
    summary = {"name": spec.name, **asdict(spec), "n_params": n_params(model), "updates": step,
               "train_time_s": train_time, "ms_per_update": 1000 * train_time / max(1, step),
               "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
               "nonfinite_skipped_updates": nonfinite, "resumed_from_step": resumed_from,
               "final_dev_acc_trained_cell": trained,
               "did_not_learn": bool(trained < C.DID_NOT_LEARN_FACTOR / spec.K),
               "did_not_learn_rule": f"final dev acc on trained cell < {C.DID_NOT_LEARN_FACTOR} x 1/K"}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    (out / "last.pt").unlink(missing_ok=True)
    return summary


def load_final(run_dir, device):
    ck = torch.load(Path(run_dir) / "final.pt", map_location=device, weights_only=False)
    spec = RunSpec(**ck["spec"])
    model = spec.make_model().to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), spec
