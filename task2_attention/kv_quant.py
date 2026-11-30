"""Group-wise asymmetric KV quantisation with real bit-packing.

Convention (fixed for every layout and bit width): groups of 64 elements;
    offset = group min (stored FP16), scale = (max - min) / (2^b - 1) (stored FP16; 0 -> 1),
    code = clamp(round_half_even((x - offset16) / scale16), 0, 2^b - 1),  x_hat = code * scale16 + offset16.
The "zero point" is therefore the FP16 float offset, not an integer zero point. Codes are packed little-endian,
8/b codes per byte. Layouts on a cache tensor (B, H_kv, L, d_h):
    tokenwise : a group = 64 contiguous channels of one head at one token        (KIVI's layout for V)
    channel   : a group = 64 consecutive tokens of one channel of one head       (KIVI's layout for K)
Only the first floor(L/64)*64 tokens are quantised; the trailing L mod 64 tokens stay FP16 (both layouts).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import config as C

G = C.C_GROUP


def quantize(x, bits):
    """x (..., 64) -> codes uint8 (..., 64), scale fp16 (..., 1), offset fp16 (..., 1)."""
    xf = x.float()
    mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale16 = ((mx - mn) / qmax).half()
    scale16 = torch.where(scale16 == 0, torch.ones_like(scale16), scale16)
    off16 = mn.half()
    codes = torch.clamp(torch.round((xf - off16.float()) / scale16.float()), 0, qmax).to(torch.uint8)
    return codes, scale16, off16


def dequantize(codes, scale16, off16, dtype=torch.float16):
    return (codes.float() * scale16.float() + off16.float()).to(dtype)


def pack(codes, bits):
    """uint8 codes (..., 64) in [0, 2^b) -> packed uint8 (..., 64*b/8)."""
    per = 8 // bits
    c = codes.reshape(*codes.shape[:-1], codes.shape[-1] // per, per).to(torch.int32)
    out = torch.zeros(c.shape[:-1], dtype=torch.int32, device=codes.device)
    for i in range(per):
        out |= c[..., i] << (bits * i)
    return out.to(torch.uint8)


def unpack(packed, bits):
    per = 8 // bits
    p = packed.to(torch.int32)
    parts = [(p >> (bits * i)) & (2 ** bits - 1) for i in range(per)]
    return torch.stack(parts, -1).reshape(*packed.shape[:-1], packed.shape[-1] * per).to(torch.uint8)


def to_groups(x, layout):
    """(B, H, n, d) with n % 64 == 0 -> (..., 64) groups."""
    B, H, n, d = x.shape
    if layout == "tokenwise":
        return x.reshape(B, H, n, d // G, G)
    if layout == "channel":
        return x.reshape(B, H, n // G, G, d).transpose(-1, -2)
    raise ValueError(layout)


def from_groups(g, layout, shape):
    B, H, n, d = shape
    if layout == "tokenwise":
        return g.reshape(B, H, n, d)
    return g.transpose(-1, -2).reshape(B, H, n, d)


@dataclass
class Packed:
    """One packed cache tensor: bit-packed codes + FP16 scale/offset per group + FP16 trailing residual."""
    packed: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    residual: torch.Tensor
    layout: str
    bits: int
    full_shape: tuple

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.packed, self.scale, self.offset, self.residual))

    def n_groups(self):
        return self.scale.numel()


def encode(x, layout, bits):
    """Quantise the complete 64-token prefix of x (B, H, L, d) and keep the rest FP16."""
    B, H, L, d = x.shape
    n = (L // G) * G
    codes, s, o = quantize(to_groups(x[:, :, :n], layout), bits)
    return Packed(pack(codes, bits), s, o, x[:, :, n:].to(torch.float16).clone(), layout, bits, (B, H, n, d))


def decode(p: Packed, dtype=torch.float16):
    codes = unpack(p.packed, p.bits)
    full = from_groups(dequantize(codes, p.scale, p.offset, dtype), p.layout, p.full_shape)
    return torch.cat([full, p.residual.to(dtype)], dim=2)


def fake_quant(x, layout, bits):
    """Dequantised values without going through the bit packer (used as the working cache).
    `decode(encode(x))` must reproduce this exactly; that is checked in tests and per prompt."""
    B, H, L, d = x.shape
    n = (L // G) * G
    codes, s, o = quantize(to_groups(x[:, :, :n], layout), bits)
    full = from_groups(dequantize(codes, s, o, x.dtype), layout, (B, H, n, d))
    return torch.cat([full, x[:, :, n:]], dim=2)


def payload_bytes(n_elems, bits):
    return n_elems * bits // 8


LAYOUTS = {"int4_tokenwise": ("tokenwise", "tokenwise", 4), "int4_kivi": ("channel", "tokenwise", 4),
           "kivi2": ("channel", "tokenwise", 2)}


class QuantStream:
    """Keeps a working (dequantised FP16) DynamicCache consistent with a packed cache while tokens are
    appended: whenever >= 64 not-yet-quantised tokens exist in a layer, the oldest 64 are quantised (same
    layout, bits and convention as the prompt cache) and replaced by their dequantised values."""

    def __init__(self, k_layout, v_layout, bits, n_quantized, group_bytes_so_far):
        self.k_layout, self.v_layout, self.bits = k_layout, v_layout, bits
        self.nq = n_quantized                       # tokens already quantised (same for every layer)
        self.group_bytes = group_bytes_so_far       # packed payload + metadata bytes, all layers
        self.groups_added_during_decode = 0

    def update(self, cache):
        L = cache.layers[0].keys.shape[-2]
        while L - self.nq >= G:
            sl = slice(self.nq, self.nq + G)
            for layer in cache.layers:
                for attr, layout in (("keys", self.k_layout), ("values", self.v_layout)):
                    t = getattr(layer, attr)
                    seg = t[:, :, sl]
                    p = encode(seg, layout, self.bits)
                    t[:, :, sl] = decode(p, t.dtype)
                    self.group_bytes += p.nbytes()          # residual is empty for a full 64-token block
            self.nq += G
            self.groups_added_during_decode += 1

    def live_bytes(self, cache):
        L = cache.layers[0].keys.shape[-2]
        per_tok_fp16 = sum(2 * l.keys.shape[1] * l.keys.shape[-1] * 2 for l in cache.layers)
        return self.group_bytes + (L - self.nq) * per_tok_fp16
