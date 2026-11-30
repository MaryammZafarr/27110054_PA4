"""Byte accounting and real bit-packing.

Conventions (fixed for Q1/Q2/Q3):
* asymmetric uniform quantizer, groups of 128 consecutive *input columns* within one output row;
* per group: one FP16 scale (16 bits) and one integer zero-point stored with b bits;
* integer codes and zero-points are bit-packed little-endian into a uint8 stream, each tensor
  byte-aligned separately; if d_in is not a multiple of 128 the last group is padded and the
  padded codes are stored (they count toward bytes);
* everything that is not an eligible projection (embeddings, norms, biases) stays FP16; the
  tied embedding / lm_head matrix is counted once.

Sparse FP16 model (pruning): 1 mask bit per eligible weight + 16 bits per nonzero, each
projection byte-aligned. This is a *storage model*, not an executable kernel.
"""
from __future__ import annotations

import math

import torch

from . import config as C


def quant_bytes(d_out, d_in, bits, group=C.GROUP_SIZE):
    gpr = math.ceil(d_in / group)
    n_groups = d_out * gpr
    payload = math.ceil(d_out * gpr * group * bits / 8)
    scales = n_groups * C.SCALE_BITS // 8
    zeros = math.ceil(n_groups * bits / 8)
    return {"payload": payload, "scales": scales, "zeros": zeros, "total": payload + scales + zeros,
            "n_groups": n_groups, "padded_cols": gpr * group - d_in}


def sparse_fp16_bytes(numel, nnz):
    mask = math.ceil(numel / 8)
    return {"mask": mask, "values": 2 * nnz, "total": mask + 2 * nnz}


def nm24_bytes(numel):
    """NVIDIA-style 2:4 compressed layout estimate: 2 FP16 values + 2-bit index per kept value."""
    kept = numel // 2
    return {"values": 2 * kept, "index": math.ceil(kept * 2 / 8), "total": 2 * kept + math.ceil(kept * 2 / 8)}


# ----------------------------------------------------------------------------- real packing
def pack_bits(codes: torch.Tensor, bits: int, chunk: int = 1 << 22) -> torch.Tensor:
    """Pack integer codes in [0, 2^bits) into a little-endian uint8 bit stream.
    Processed in chunks of `chunk` codes (a multiple of 8, so chunk boundaries are byte boundaries)."""
    flat = codes.reshape(-1)
    if flat.numel() > chunk:
        return torch.cat([pack_bits(flat[i:i + chunk], bits, chunk) for i in range(0, flat.numel(), chunk)])
    flat = flat.to(torch.int32)
    assert int(flat.min()) >= 0 and int(flat.max()) < (1 << bits)
    shifts = torch.arange(bits, device=flat.device, dtype=torch.int32)
    bitmat = ((flat[:, None] >> shifts) & 1).to(torch.uint8).reshape(-1)
    pad = (-bitmat.numel()) % 8
    if pad:
        bitmat = torch.cat([bitmat, bitmat.new_zeros(pad)])
    weights = (1 << torch.arange(8, device=flat.device, dtype=torch.int32))
    return (bitmat.view(-1, 8).to(torch.int32) * weights).sum(1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    b = ((packed.to(torch.int32)[:, None] >> torch.arange(8, device=packed.device, dtype=torch.int32)) & 1)
    b = b.reshape(-1)[: n * bits].view(n, bits)
    return (b * (1 << torch.arange(bits, device=packed.device, dtype=torch.int32))).sum(1)


def packed_serialized_bytes(codes, scales_fp16, zeros, bits):
    """Actual bytes of the serialized tensors for one projection."""
    pc = pack_bits(codes, bits)
    pz = pack_bits(zeros, bits)
    return {"payload": pc.numel(), "scales": scales_fp16.numel() * 2, "zeros": pz.numel(),
            "total": pc.numel() + scales_fp16.numel() * 2 + pz.numel()}


def model_quant_bytes(shapes_bits, non_eligible_fp16_bytes):
    """shapes_bits: iterable of (d_out, d_in, bits)."""
    el = sum(quant_bytes(o, i, b)["total"] for o, i, b in shapes_bits)
    return {"eligible_bytes": el, "non_eligible_fp16_bytes": non_eligible_fp16_bytes,
            "total_bytes": el + non_eligible_fp16_bytes}
