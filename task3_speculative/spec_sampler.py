"""Exact speculative sampling (Leviathan et al., 2023), written for this assignment.

One round, with the emitted-but-uncached tokens of each model kept as `pending`:
  1. draft proposal: the draft consumes its pending tokens and samples d_1..d_g autoregressively from q
     (g = min(gamma, cap - emitted - 1); proposing stops early at an EOS proposal);
  2. one target verification pass over [target pending, d_1..d_g] gives p at every proposal and one more;
  3. accept d_i with probability min(1, p(d_i)/q(d_i)) (u * q < p, u ~ U[0,1)); at the first rejection sample
     from the normalised positive residual [p - q]_+; if every proposal is accepted (and the last is not EOS)
     sample a bonus token from the target distribution after d_g;
  4. caches: the target keeps [pending, accepted proposals] and its new pending token is the residual/bonus
     token; the draft keeps what it consumed up to the last accepted proposal it has seen, and its pending
     list holds the remaining accepted proposal (when d_g was accepted) plus the new token.
The same function drives the real models (`lm.HFLM`) and the Markov toy (`MarkovLM`), so the exactness test
exercises the production code path. `residual="p"` is the deliberately wrong negative control.
"""
from __future__ import annotations

import torch

from . import config as C
from .lm import Timer, probs_from_logits, sample, uniform


def speculative_generate(target, draft, prompt_ids, gamma, cap, gen, ignore_eos=False, residual="positive",
                         timer: Timer | None = None, on_verify=None, keep_rounds=True, _fault=None, _history=None):
    """Exact speculative sampling of up to `cap` tokens after `prompt_ids`.

    `on_verify(target, n_cached_before, fed_tokens, logits)` is called after every verification pass and
    `_history["seq"]` (if given) tracks prompt + emitted tokens (both for the cache checks). `_fault` exists only
    for the negative control "no_target_rollback" (rejected proposals stay in the target cache).
    """
    eos = set(C.EOS_IDS)
    dev = target.device
    if timer:
        timer.start()
    target.prefill(prompt_ids[:-1])
    draft.prefill(prompt_ids[:-1])
    if timer:
        timer.lap("prefill")
    out = []
    t_pend, d_pend = [prompt_ids[-1]], [prompt_ids[-1]]
    rounds = []
    stats = dict(proposed=0, examined=0, accepted=0, rounds=0, target_passes=0, draft_passes=0, bonus=0,
                 residual_samples=0, one_token_rounds=0, full_accept_rounds=0)
    accept_by_pos = [[0, 0] for _ in range(gamma)]          # [examined, accepted] per proposal index
    finished = False
    while len(out) < cap and not finished:
        g = min(gamma, cap - len(out) - 1)
        rt = {}
        t0 = timer.now() if timer else 0.0
        # ---------------------------------------------------------------- 1. draft proposal
        props, qs, feed = [], [], d_pend
        for _ in range(g):
            q = probs_from_logits(draft.step(feed)[-1])
            x = sample(q, gen)
            props.append(x)
            qs.append(q)
            feed = [x]
            if x in eos and not ignore_eos:
                break
        d_consumed = len(d_pend) + max(len(props) - 1, 0) if props else 0
        if timer:
            t1 = timer.now()
            rt["draft_ms"] = 1e3 * (t1 - t0)
        # ---------------------------------------------------------------- 2. target verification
        n_t0 = target.n
        lp = target.step(t_pend + props)
        if timer:
            t2 = timer.now()
            rt["verify_ms"] = 1e3 * (t2 - t1)
        # ---------------------------------------------------------------- 3. accept / residual / bonus
        P = probs_from_logits(lp[len(t_pend) - 1:])            # rows: before d_1, ..., before d_g, after d_g
        if on_verify is not None:
            on_verify(target, n_t0, t_pend + props, lp)
        k, new, ended = 0, None, False
        for i, x in enumerate(props):
            accept_by_pos[i][0] += 1
            if uniform(gen, dev) * qs[i][x] < P[i, x]:
                k += 1
                accept_by_pos[i][1] += 1
                if x in eos and not ignore_eos:
                    ended = True
                    break
            else:
                r = P[i] if residual == "p" else torch.clamp(P[i] - qs[i], min=0.0)
                if float(r.sum()) <= 0.0:                       # p == q numerically: rejection had probability 0
                    r = P[i]
                new = sample(r / r.sum(), gen)
                stats["residual_samples"] += 1
                break
        if new is None and not ended:                           # all proposals accepted (or g == 0): bonus token
            new = sample(P[k], gen)
            stats["bonus"] += 1
        emitted = props[:k] + ([new] if new is not None else [])
        if new is not None and new in eos and not ignore_eos:
            ended = True
        if timer:
            t3 = timer.now()
            rt["accept_ms"] = 1e3 * (t3 - t2)
        # ---------------------------------------------------------------- 4. cache rollback / advancement
        if _fault != "no_target_rollback":
            target.crop(n_t0 + len(t_pend) + k)
        t_pend = [new] if new is not None else []
        if props:
            keep = min(k, len(props) - 1)
            draft.crop(draft.n - d_consumed + len(d_pend) + keep)
            d_pend = props[keep:k] + ([new] if new is not None else [])
        else:
            d_pend = d_pend + ([new] if new is not None else [])
        out.extend(emitted)
        if _history is not None:
            _history["seq"] = list(prompt_ids) + out
        if _fault is None:                                          # caches represent exactly the returned text
            assert target.n + len(t_pend) == len(prompt_ids) + len(out), "target cache out of sync"
            assert draft.n + len(d_pend) == len(prompt_ids) + len(out), "draft cache out of sync"
        if timer:
            rt["cache_ms"] = 1e3 * (timer.now() - t3)
        examined = min(k + 1, len(props)) if not (ended and k == len(props)) else len(props)
        stats["proposed"] += len(props)
        stats["examined"] += examined
        stats["accepted"] += k
        stats["rounds"] += 1
        stats["target_passes"] += 1
        stats["draft_passes"] += len(props)
        stats["one_token_rounds"] += int(g == 0)
        stats["full_accept_rounds"] += int(bool(props) and k == len(props))
        finished = ended
        if keep_rounds:
            rounds.append(dict(g=g, proposed=len(props), examined=examined, accepted=k, emitted=len(emitted),
                               bonus=int(new is not None and k == len(props)), eos=int(ended), **rt))
    eos_hit = bool(out) and out[-1] in eos and not ignore_eos
    stats.update(output_tokens=len(out), termination="eos" if eos_hit else "cap",
                 accept_by_pos=accept_by_pos)
    return {"tokens": out, "stats": stats, "rounds": rounds}


# ---------------------------------------------------------------------------------------------- Markov toy
class MarkovLM:
    """Second-order Markov 'language model' with the HFLM interface (prefill / step / crop / n).

    The cache is the token list itself, so a wrong rollback changes the conditioning context and is caught by
    the joint-distribution test. `table[a, b]` = log P(next | x_{t-2}=a, x_{t-1}=b).
    """

    def __init__(self, table):
        self.table = table
        self.device = table.device
        self.toks = []
        self.n = 0

    def _row(self, i):
        a = self.toks[i - 1] if i >= 1 else 0
        return self.table[a, self.toks[i]]

    def prefill(self, ids):
        self.toks = list(ids)
        self.n = len(self.toks)
        return None

    def step(self, ids):
        start = len(self.toks)
        self.toks.extend(ids)
        self.n = len(self.toks)
        return torch.stack([self._row(i) for i in range(start, len(self.toks))])

    def crop(self, n):
        assert 0 <= n <= self.n
        self.toks = self.toks[:n]
        self.n = n


def markov_tables(seed, k=None, floor=None):
    """Random 2nd-order transition table over k symbols: (1 - floor) * Dirichlet(1) + floor / k, as log-probs.

    Dirichlet(1) rows are normalised Exp(1) draws from a seeded CPU generator; every probability is >= floor/k.
    """
    k = k or C.MARKOV_SYMBOLS
    floor = C.MARKOV_FLOOR if floor is None else floor
    g = torch.Generator().manual_seed(int(seed))
    raw = -torch.log(torch.rand(k, k, k, generator=g, dtype=torch.float64))
    raw = raw / raw.sum(-1, keepdim=True)
    return ((1 - floor) * raw + floor / k).log().float()


def markov_joint(target_table, prefix, length, eos=None):
    """Exact probability of every token sequence of the given length after `prefix` (EOS ends a sequence)."""
    k = target_table.shape[-1]
    out = {}

    def rec(toks, prob, depth):
        if depth == length or (eos is not None and toks[len(prefix):] and toks[-1] == eos):
            out[tuple(toks[len(prefix):])] = out.get(tuple(toks[len(prefix):]), 0.0) + prob
            return
        a = toks[-2] if len(toks) >= 2 else 0
        row = target_table[a, toks[-1]].exp()
        for x in range(k):
            rec(toks + [x], prob * float(row[x]), depth + 1)

    rec(list(prefix), 1.0, 0)
    return out
