"""Model wrappers shared by every sampler: a batch-1 cached LM, seeded categorical sampling, a timer that
synchronises CUDA, in-repo LoRA (no peft) with merging, and a left-padded batched sampler with per-row seeds.

All probabilities are formed in FP32 from the model logits: p = softmax(logits / T); top-p = 1 keeps the full
vocabulary. Sampling is inverse-CDF with one uniform per draw from the caller's torch.Generator, so a sequence
is a deterministic function of its seed and the model outputs.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

from . import config as C


# ---------------------------------------------------------------------------------------------- timing
class Timer:
    """Accumulates wall time per key; synchronises CUDA before every reading when `sync` is set."""

    def __init__(self, device, sync=True):
        self.cuda = device.type == "cuda" and sync
        self.t = {}
        self._last = None

    def now(self):
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def start(self):
        self._last = self.now()

    def lap(self, key):
        t = self.now()
        self.t[key] = self.t.get(key, 0.0) + (t - self._last)
        self._last = t
        return t


# ---------------------------------------------------------------------------------------------- sampling
def probs_from_logits(logits):
    return torch.softmax(logits.float() / C.TEMPERATURE, dim=-1)


def uniform(gen, device):
    return torch.rand((), generator=gen, device=device)


def sample(p, gen):
    """One draw from the categorical p (1-D, sums to ~1) by inverse CDF; zero-probability entries are never hit."""
    cdf = torch.cumsum(p, 0)
    u = uniform(gen, p.device) * cdf[-1]
    return int(torch.searchsorted(cdf, u.reshape(1), right=True).clamp_(max=p.numel() - 1).item())


def make_gen(seed, device):
    return torch.Generator(device=device).manual_seed(int(seed))


# ---------------------------------------------------------------------------------------------- cached LM
class HFLM:
    """Batch-1 wrapper around a causal LM with an explicit KV cache.

    `prefill(ids)` builds the cache; `step(ids)` appends tokens and returns FP32 logits for every fed token;
    `crop(n)` rolls the cache back to its first n positions. `n` is always the number of cached tokens.
    """

    def __init__(self, model, autocast=False):
        self.model = model
        self.device = next(model.parameters()).device
        self.autocast = autocast and self.device.type == "cuda"
        self.cache = None
        self.n = 0

    def _fwd(self, ids, keep):
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.autocast):
            out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True, logits_to_keep=keep)
        return out.logits[0].float()

    def prefill(self, ids):
        self.cache = DynamicCache()
        self.n = 0
        if not ids:
            return None
        lg = self._fwd(ids, 1)
        self.n = len(ids)
        return lg

    def step(self, ids):
        lg = self._fwd(ids, len(ids))
        self.n += len(ids)
        return lg

    def crop(self, n):
        assert 0 <= n <= self.n
        if n < self.n:
            self.cache.crop(n)
        self.n = n
        assert self.cache.get_seq_length() == n, (self.cache.get_seq_length(), n)


@torch.no_grad()
def full_logits(model, ids, keep=None, autocast=False):
    """No-cache forward over `ids`; FP32 logits of the last `keep` positions (all if None)."""
    dev = next(model.parameters()).device
    x = torch.tensor([ids], device=dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=autocast and dev.type == "cuda"):
        out = model(input_ids=x, use_cache=False, logits_to_keep=keep or 0)
    return out.logits[0].float()


# ---------------------------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B A x with the base Linear frozen; A ~ Kaiming-uniform(a=sqrt 5), B = 0."""

    def __init__(self, base: nn.Linear, r, alpha, gen):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device="cpu"))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=gen)
        self.A.data = self.A.data.to(dev)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))

    def forward(self, x):
        out = self.base(x)
        if not torch.is_autocast_enabled(x.device.type):     # outside autocast compute the adapter in FP32
            x = x.to(self.A.dtype)
        lo = F.linear(F.linear(x, self.A), self.B)
        return out + (lo * self.scale).to(out.dtype)


def lora_modules(model):
    for li, layer in enumerate(model.model.layers):
        for name in C.LORA_TARGETS:
            yield li, name, layer.self_attn


def add_lora(model, seed):
    """Wrap q/k/v/o projections in place (layer order, then q, k, v, o); A drawn from one CPU generator."""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(int(seed))
    for _, name, attn in lora_modules(model):
        setattr(attn, name, LoRALinear(getattr(attn, name), C.LORA_R, C.LORA_ALPHA, gen))
    return [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]


def lora_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")}


def load_lora_state(model, state):
    params = dict(model.named_parameters())
    for n, v in state.items():
        params[n].data.copy_(v.to(params[n].device))


@torch.no_grad()
def merge_lora(fresh_model, state):
    """W <- fp16(fp32(W) + (alpha / r) * B A) on a fresh backbone; returns the number of merged matrices."""
    n = 0
    for li, name, attn in lora_modules(fresh_model):
        key = f"model.layers.{li}.self_attn.{name}"
        A, B = state[key + ".A"].float(), state[key + ".B"].float()
        lin = getattr(attn, name)
        w = lin.weight
        w.copy_((w.float() + (C.LORA_ALPHA / C.LORA_R) * (B.to(w.device) @ A.to(w.device))).to(w.dtype))
        n += 1
    return n


def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    adapter = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B"))
    return {"total_params": total, "adapter_params": adapter, "backbone_params": total - adapter,
            "adapter_fraction": adapter / max(total - adapter, 1)}


# ---------------------------------------------------------------------------------------------- generation
def generate_one(lm: HFLM, prompt_ids, cap, gen, ignore_eos=False, timer=None):
    """Plain autoregressive sampling from one model (the target-only reference and every bank generator).

    The cache holds the prompt minus its last token; each step feeds the pending token, exactly as the
    speculative sampler does, so both share the split-prefill layout checked in `checks.real_model_cache`.
    """
    eos = set(C.EOS_IDS)
    if timer:
        timer.start()
    lm.prefill(prompt_ids[:-1])
    if timer:
        timer.lap("prefill")
    out, pend, steps = [], [prompt_ids[-1]], 0
    while len(out) < cap:
        lg = lm.step(pend)[-1]
        steps += 1
        if timer:
            timer.lap("forward")
        x = sample(probs_from_logits(lg), gen)
        if timer:
            timer.lap("sample")
        out.append(x)
        pend = [x]
        if x in eos and not ignore_eos:
            break
    term = "eos" if out and out[-1] in eos and not ignore_eos else "cap"
    return {"tokens": out, "termination": term, "forward_passes": steps}


@torch.no_grad()
def generate_batch(model, prompts, cap, seeds, autocast=False):
    """Left-padded batched sampling, row i drawn with its own generator seeded by seeds[i].

    Used where batch-1 speed is irrelevant (teacher pool, dev bank, standalone accuracy). Finished rows keep
    being fed EOS but their samples are discarded. Returns per row: tokens, termination.
    """
    dev = next(model.parameters()).device
    eos = set(C.EOS_IDS)
    pad = next((e for e in C.EOS_IDS if e >= 0), 0)        # any valid id: padded positions are masked
    L = max(len(p) for p in prompts)
    ids = torch.tensor([[pad] * (L - len(p)) + list(p) for p in prompts], device=dev)
    mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=dev)
    gens = [make_gen(s, dev) for s in seeds]
    cache = DynamicCache()
    outs = [[] for _ in prompts]
    done = [False] * len(prompts)
    feed = ids
    for _ in range(cap):
        pos = (mask.cumsum(-1) - 1).clamp_(min=0)[:, -feed.shape[1]:]
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast and dev.type == "cuda"):
            out = model(input_ids=feed, attention_mask=mask, position_ids=pos, past_key_values=cache,
                        use_cache=True, logits_to_keep=1)
        P = probs_from_logits(out.logits[:, -1])
        nxt = []
        for i in range(len(prompts)):
            if done[i]:
                nxt.append(pad)
                continue
            x = sample(P[i], gens[i])
            outs[i].append(x)
            done[i] = x in eos
            nxt.append(x)
        if all(done):
            break
        feed = torch.tensor(nxt, device=dev)[:, None]
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
    return [{"tokens": o, "termination": "eos" if o and o[-1] in eos else "cap"} for o in outs]
