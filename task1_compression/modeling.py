"""Model loading, eligible-projection enumeration, parameter accounting and weight restore."""
from __future__ import annotations

import platform
from dataclasses import dataclass

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config as C


@dataclass
class Eligible:
    name: str          # e.g. model.layers.3.mlp.up_proj
    layer: int
    proj: str          # e.g. up_proj
    module: torch.nn.Linear

    @property
    def shape(self):
        return tuple(self.module.weight.shape)   # (d_out, d_in)

    @property
    def numel(self):
        return self.module.weight.numel()


def load_model(model_id=C.MODEL_ID, revision=None, device="cuda", dtype=torch.float16):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype, attn_implementation=C.ATTN_IMPL)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def get_proj(layer, proj):
    return getattr(layer.self_attn if proj in C.ATTN_PROJ else layer.mlp, proj)


def eligible_linears(model):
    out = []
    for i, layer in enumerate(model.model.layers):
        for p in C.ELIGIBLE:
            mod = get_proj(layer, p)
            name = f"model.layers.{i}.{'self_attn' if p in C.ATTN_PROJ else 'mlp'}.{p}"
            out.append(Eligible(name, i, p, mod))
    return out


def check_eligible(model):
    """Unit check: exactly 7 Linear projections per block, none tied to embeddings/lm_head."""
    el = eligible_linears(model)
    n_layers = model.config.num_hidden_layers
    assert len(el) == 7 * n_layers, len(el)
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    expect = {
        "q_proj": (cfg.num_attention_heads * hd, cfg.hidden_size),
        "k_proj": (cfg.num_key_value_heads * hd, cfg.hidden_size),
        "v_proj": (cfg.num_key_value_heads * hd, cfg.hidden_size),
        "o_proj": (cfg.hidden_size, cfg.num_attention_heads * hd),
        "gate_proj": (cfg.intermediate_size, cfg.hidden_size),
        "up_proj": (cfg.intermediate_size, cfg.hidden_size),
        "down_proj": (cfg.hidden_size, cfg.intermediate_size),
    }
    excluded = {model.get_input_embeddings().weight.data_ptr(), model.get_output_embeddings().weight.data_ptr()}
    ptrs = set()
    for e in el:
        assert isinstance(e.module, torch.nn.Linear)
        assert e.shape == expect[e.proj], (e.name, e.shape, expect[e.proj])
        ptr = e.module.weight.data_ptr()
        assert ptr not in excluded and ptr not in ptrs, f"{e.name} shares storage"
        ptrs.add(ptr)
    return {"n_eligible_matrices": len(el), "shapes": {k: list(v) for k, v in expect.items()}}


def param_accounting(model):
    """Count unique parameters once (tied embedding/lm_head counted once)."""
    seen, total, tied = {}, 0, False
    for name, p in model.named_parameters(remove_duplicate=False):
        ptr = p.data_ptr()
        if ptr in seen:
            tied = True
            continue
        seen[ptr] = name
        total += p.numel()
    el = eligible_linears(model)
    n_el = sum(e.numel for e in el)
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    return {
        "unique_params": total,
        "eligible_params": n_el,
        "non_eligible_params": total - n_el,
        "tied_embeddings": bool(emb.data_ptr() == head.data_ptr()),
        "tied_detected_by_named_parameters": tied,
        "embedding_params": emb.numel(),
        "fp16_bytes_total": total * 2,
        "fp16_bytes_eligible": n_el * 2,
        "fp16_bytes_non_eligible": (total - n_el) * 2,
    }


class Snapshot:
    """CPU copy of the original decoder-layer tensors; every condition restarts from it."""

    def __init__(self, model):
        self.tensors = {k: v.detach().to("cpu", copy=True) for k, v in model.model.layers.state_dict().items()}
        self.checksum = self._checksum(model)

    @staticmethod
    def _checksum(model):
        s = 0.0
        for i in (0, len(model.model.layers) // 2, len(model.model.layers) - 1):
            for t in model.model.layers[i].state_dict().values():
                s += float(t.float().abs().sum())
        return s

    @torch.no_grad()
    def restore(self, model, layers=None):
        sd = model.model.layers.state_dict()
        for k, v in self.tensors.items():
            if layers is not None and int(k.split(".")[0]) not in layers:
                continue
            sd[k].copy_(v, non_blocking=True)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        if layers is None:
            assert abs(self._checksum(model) - self.checksum) <= 1e-6 * max(1.0, abs(self.checksum)), "restore failed"


def environment(model, revision):
    env = {
        "model_id": C.MODEL_ID,
        "model_revision": revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "attn_implementation": getattr(model.config, "_attn_implementation", C.ATTN_IMPL),
        "dtype": str(next(model.parameters()).dtype),
        "seed": C.SEED,
    }
    try:
        import huggingface_hub
        env["huggingface_hub"] = huggingface_hub.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        env["cuda_device"] = torch.cuda.get_device_name(0)
        env["cuda_version"] = torch.version.cuda
        env["cuda_capability"] = list(torch.cuda.get_device_capability(0))
    return env


def seed_all(seed=C.SEED):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
