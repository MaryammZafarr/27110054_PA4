"""Two-block pre-norm decoder used for every Part B condition. Only the attention operator differs.

Embedding (256 x 128, learned) + fixed sinusoidal positions -> 2 x [x + Attn(LN x); x + MLP(LN x)] -> LN -> head.
The head maps to the 256-token vocabulary; the loss and the prediction use only the 64 value logits (IDs 128-191)
at the marked query positions, so this is query-position classification, not next-token LM loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .attention import apply_attention, sinusoidal


class Attention(nn.Module):
    def __init__(self, kind, n_local=None, local_w=None):
        super().__init__()
        self.kind, self.n_local, self.local_w = kind, n_local, local_w
        self.qkv = nn.Linear(C.D_MODEL, 3 * C.D_MODEL)
        self.out = nn.Linear(C.D_MODEL, C.D_MODEL)

    def forward(self, x, override=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, C.N_HEADS, C.HEAD_DIM).permute(2, 0, 3, 1, 4)
        kind = override or self.kind
        if kind == "window_test":            # train-dense / test-window isolation control
            kind = "window"
        y = apply_attention(kind, q, k, v, n_local=self.n_local, local_w=self.local_w)
        return self.out(y.transpose(1, 2).reshape(B, T, C.D_MODEL))


class Block(nn.Module):
    def __init__(self, kind, **kw):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(C.D_MODEL), nn.LayerNorm(C.D_MODEL)
        self.attn = Attention(kind, **kw)
        self.mlp = nn.Sequential(nn.Linear(C.D_MODEL, C.MLP_MULT * C.D_MODEL), nn.GELU(),
                                 nn.Linear(C.MLP_MULT * C.D_MODEL, C.D_MODEL))

    def forward(self, x, override=None):
        x = x + self.attn(self.ln1(x), override)
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, kind, n_local=None, local_w=None, max_len=8192):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(C.VOCAB, C.D_MODEL)
        self.register_buffer("pos", sinusoidal(max_len, C.D_MODEL), persistent=False)
        self.blocks = nn.ModuleList([Block(kind, n_local=n_local, local_w=local_w) for _ in range(C.N_LAYERS)])
        self.ln_f = nn.LayerNorm(C.D_MODEL)
        self.head = nn.Linear(C.D_MODEL, C.VOCAB)

    def forward(self, tokens, override=None):
        x = self.emb(tokens) + self.pos[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x, override)
        return self.head(self.ln_f(x))

    def query_logits(self, tokens, qpos, override=None):
        """Value-space logits (N, K, 64) at the query positions qpos (N, K)."""
        h = self(tokens, override)
        idx = qpos.unsqueeze(-1).expand(-1, -1, h.shape[-1])
        return h.gather(1, idx)[..., C.VALUE_LO:C.VALUE_HI]


def mqar_loss(model, tokens, qpos, answers, override=None):
    """Mean cross-entropy over every supervised query; all other positions are masked out."""
    logits = model.query_logits(tokens, qpos, override)
    target = answers - C.VALUE_LO
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1))
    acc = (logits.argmax(-1) == target).float().mean()
    return loss, acc


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
