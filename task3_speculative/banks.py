"""Prefix banks: one sampled response (cap 192, T = 1) per held-out prompt and bank, and the saved positions.

The record schema, prompt list, generation seed (6304 + 10007 * j + bank offset) and position rule follow
`scripts/setup_data.py --prefix-banks`. That script cannot run under the pinned transformers 4.57.1 (its
`model.generate(..., generator=...)` raises ValueError), so the teacher and original-draft banks are produced
here with `lm.generate_one`, the same plain sampler that is the target-only reference. The exact-speculative
bank uses `spec_sampler.speculative_generate` with the original draft at gamma = 4, and each student bank uses
that student's selected merged checkpoint (its producing checkpoint is stored in every record).
"""
from __future__ import annotations

from . import config as C
from .data import bank_positions, read_jsonl, write_jsonl
from .lm import HFLM, generate_one, make_gen
from .spec_sampler import speculative_generate


def bank_seed(prompt, bank):
    return C.SEED + 10007 * prompt["index"] + C.BANK_SEED_OFFSET[bank]


def make_bank(bank, prompts, device, model=None, target=None, draft=None, producing_checkpoint=None,
              seq_path=None, log=print):
    """Generate (resumably) one response per prompt; returns (bank records, sequence records)."""
    seqs = {r["prompt_id"]: r for r in read_jsonl(seq_path)} if seq_path else {}
    todo = [p for p in prompts if p["id"] not in seqs]
    for i, p in enumerate(todo):
        seed = bank_seed(p, bank)
        gen = make_gen(seed, device)
        if bank == "exact_spec_original_gamma4":
            r = speculative_generate(HFLM(target), HFLM(draft), p["ids"], C.BANK_SPEC_GAMMA, C.BANK_CAP, gen,
                                     keep_rounds=False)
            toks, term = r["tokens"], r["stats"]["termination"]
        else:
            g = generate_one(HFLM(model), p["ids"], C.BANK_CAP, gen)
            toks, term = g["tokens"], g["termination"]
        rec = {"prompt_id": p["id"], "bank": bank, "domain": p["domain"], "workload": p["workload"],
               "tokens": toks, "termination": term, "source_generation_seed": seed,
               "producing_checkpoint": producing_checkpoint}
        seqs[p["id"]] = rec
        if seq_path:
            with open(seq_path, "a", encoding="utf-8") as f:
                import json
                f.write(json.dumps(rec) + "\n")
        if (i + 1) % 20 == 0:
            log(f"  bank {bank}: {len(seqs)}/{len(prompts)}")
    records = []
    for p in prompts:
        s = seqs[p["id"]]
        for pos in bank_positions(p["id"], bank, len(s["tokens"])):
            records.append({"prompt_id": p["id"], "domain": p["domain"], "workload": p["workload"], "bank": bank,
                            "position": pos, "prompt": p["text"], "response_prefix_token_ids": s["tokens"][:pos - 1],
                            "source_length": len(s["tokens"]), "source_generation_seed": s["source_generation_seed"],
                            "producing_checkpoint": s["producing_checkpoint"]})
    return records, [seqs[p["id"]] for p in prompts]


def save_bank(path, records):
    write_jsonl(path, records)
