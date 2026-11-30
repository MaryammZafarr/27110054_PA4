"""Block-by-block calibration runner (the same pattern used by the Wanda / AWQ / GPTQ code bases).

The 128 calibration sequences are pushed through the model one Transformer block at a time.
For block l the runner
  1. runs the *current* block on the current inputs while hooks collect, for each input site,
     the Gram matrix G = X^T X (FP32), sum of squares (=diag G) and sum of |x|;
  2. calls `layer_fn(l, block, stats)`, which may modify the block's weights;
  3. re-runs the modified block to measure its output error and to produce the next inputs.

`propagate="compressed"` feeds the compressed block's outputs to the next block (sequential,
as in Wanda); `propagate="dense"` feeds the original block's outputs (as in AWQ, whose scale
search uses full-precision inputs). The relative output error of a projection with weight
change dW on calibration inputs X is ||dW X^T||_F^2 / ||W X^T||_F^2 = tr(dW G dW^T)/tr(W G W^T).
"""
from __future__ import annotations

import time

import torch

from . import config as C
from .modeling import get_proj


class _Stop(Exception):
    pass


class SiteStats:
    def __init__(self, d_in, device, gram=True):
        self.G = torch.zeros(d_in, d_in, device=device, dtype=torch.float32) if gram else None
        self.sq = torch.zeros(d_in, device=device, dtype=torch.float32)
        self.abs = torch.zeros(d_in, device=device, dtype=torch.float32)
        self.n = 0

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.G is not None:
            self.G.addmm_(x.t(), x)
        self.sq += x.pow(2).sum(0)
        self.abs += x.abs().sum(0)
        self.n += x.shape[0]

    @property
    def norm(self):          # ||X_j||_2 over all calibration tokens (Wanda)
        return self.sq.sqrt()

    @property
    def mean_abs(self):      # mean |x_j| (AWQ activation statistic)
        return self.abs / max(self.n, 1)


def row_err(dW, G):
    """Per-output-row squared output error  diag(dW G dW^T)  (FP32)."""
    dW = dW.float()
    return ((dW @ G) * dW).sum(1)


def ref_energy(W, G):
    W = W.float()
    return ((W @ G) * W).sum()


class LayerwiseRunner:
    def __init__(self, model, ids, chunk=C.CHUNK):
        self.model = model
        self.layers = model.model.layers
        self.device = next(model.parameters()).device
        self.chunk = chunk
        assert ids.shape[0] % chunk == 0, "number of calibration sequences must be divisible by chunk"
        self.inps, self.kw = self._capture(ids)

    @torch.no_grad()
    def _capture(self, ids):
        store = {"hs": [], "kw": None}

        def hook(mod, args, kwargs):
            store["hs"].append((args[0] if args else kwargs["hidden_states"]).detach())
            if store["kw"] is None:
                store["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            raise _Stop

        h = self.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
        try:
            for i in range(0, ids.shape[0], self.chunk):
                try:
                    self.model(ids[i:i + self.chunk].to(self.device), use_cache=False)
                except _Stop:
                    pass
        finally:
            h.remove()
        kw = store["kw"]
        kw["use_cache"] = False
        kw.pop("past_key_values", None)
        kw.pop("past_key_value", None)
        return torch.cat(store["hs"]), kw

    @torch.no_grad()
    def forward_block(self, layer, x):
        out = torch.empty_like(x)
        for i in range(0, x.shape[0], self.chunk):
            o = layer(x[i:i + self.chunk], **self.kw)
            out[i:i + self.chunk] = o[0] if isinstance(o, tuple) else o
        return out

    @torch.no_grad()
    def _collect(self, layer, gram):
        stats = {}
        hooks = []
        for site, owner in C.SITE_OWNER.items():
            lin = get_proj(layer, owner)
            stats[site] = SiteStats(lin.in_features, self.device, gram)

            def hk(mod, args, s=stats[site]):
                s.add(args[0])
            hooks.append(lin.register_forward_pre_hook(hk))
        try:
            out = self.forward_block(layer, self.inps)
        finally:
            for h in hooks:
                h.remove()
        return stats, out

    @staticmethod
    def _rel(a, b, base):
        num = den = 0.0
        for i in range(a.shape[0]):
            num += (a[i].float() - b[i].float()).pow(2).sum().item()
            den += base[i].float().pow(2).sum().item() if base is not None else b[i].float().pow(2).sum().item()
        return num / max(den, 1e-30)

    @torch.no_grad()
    def run(self, layer_fn, gram=True, propagate="compressed", block_error=True, track_drift=False,
            verbose=True):
        records = []
        ref = self.inps.clone() if track_drift else None
        t_start = time.perf_counter()
        for idx, layer in enumerate(self.layers):
            t0 = time.perf_counter()
            stats, dense_out = self._collect(layer, gram)
            ref_out = self.forward_block(layer, ref) if track_drift else None
            t1 = time.perf_counter()
            info = layer_fn(idx, layer, stats, dense_out=dense_out, runner=self) or {}
            _sync(self.device)
            t2 = time.perf_counter()
            info = dict(info, layer=idx, stats_time_s=t1 - t0, compress_time_s=t2 - t1)
            comp_out = None
            if block_error or propagate == "compressed":
                comp_out = self.forward_block(layer, self.inps)
                upd = dense_out - self.inps                    # the block's residual update
                info["block_rel_err"] = self._rel(comp_out, dense_out, upd)
            if track_drift:
                info["hidden_drift_rel"] = self._rel(comp_out, ref_out, None)
                ref = ref_out
            self.inps = comp_out if propagate == "compressed" else dense_out
            del stats, dense_out
            records.append(info)
            if verbose and (idx % 7 == 0 or idx == len(self.layers) - 1):
                print(f"  layer {idx:2d}  block_rel_err={info.get('block_rel_err', float('nan')):.3e}"
                      f"  t={time.perf_counter() - t_start:.0f}s", flush=True)
        return records


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
