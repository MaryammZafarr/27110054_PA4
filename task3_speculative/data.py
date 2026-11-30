"""Task 3 data: the 800-prompt training pool, the 120 held-out prompts, the chat format and answer scoring.

GSM8K rows are materialised from the supplied manifests (`data/public_manifests/gsm8k_{train,test}_ids.jsonl`)
at the locked `openai/gsm8k` revision, with the same per-row hash as `scripts/setup_data.py`. Short-form data
are the supplied JSONL files. Prompt IDs follow the supplied bank script: GSM8K test rows are `GSM8K-0000`...,
training rows `GSM8K-train-0000`...; short-form rows keep their own IDs.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from pathlib import Path

from . import config as C


GZ_OUTPUTS = tuple(f"banks/{b}.jsonl" for b in C.BANK_SEED_OFFSET) + ("distill/teacher_pool.jsonl", "data/dev_bank.jsonl")


def regzip_restored(out):
    """Kaggle unpacks .gz files when it builds a dataset: re-compress restored outputs the pipeline reads as .gz."""
    import gzip as gz
    import shutil
    done = []
    for pat in GZ_OUTPUTS:
        for p in Path(out).glob(pat):
            if p.with_name(p.name + ".gz").exists():
                continue
            with open(p, "rb") as fi, gz.open(p.with_name(p.name + ".gz"), "wb") as fo:
                shutil.copyfileobj(fi, fo)
            p.unlink()
            done.append(str(p))
    return done


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stable_seed(*parts):
    """Deterministic 31-bit seed from a string key (used for rollout seeds that must survive resumption)."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "big") & 0x7FFFFFFF


def _hash_row(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode("utf8")).hexdigest()


def _gsm8k_split(split, revision):
    """Rows of openai/gsm8k `main` at the locked revision, in file order (= `datasets` row order), from the
    parquet file itself, so the pinned huggingface_hub does not have to agree with an installed `datasets`."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = [f for f in HfApi().list_repo_files("openai/gsm8k", repo_type="dataset", revision=revision)
             if f.startswith(f"main/{split}-") and f.endswith(".parquet")]
    rows = []
    for f in sorted(files):
        rows += pq.read_table(hf_hub_download("openai/gsm8k", f, repo_type="dataset", revision=revision)).to_pylist()
    return rows, sorted(files)


def materialise_gsm8k(root, revision, out_dir):
    """Write gsm8k_train.jsonl / gsm8k_test.jsonl (question, answer, gold) for the manifest rows."""
    out = {}
    for split in ("train", "test"):
        dest = Path(out_dir) / f"gsm8k_{split}.jsonl"
        if not dest.exists():
            man = read_jsonl(Path(root) / "data" / "public_manifests" / f"gsm8k_{split}_ids.jsonl")
            ds, files = _gsm8k_split(split, revision)
            rows = []
            for m in man:
                ex = {"question": ds[m["row_index"]]["question"], "answer": ds[m["row_index"]]["answer"]}
                pid = f"GSM8K-{m['order']:04d}" if split == "test" else f"GSM8K-train-{m['order']:04d}"
                rows.append({"id": pid, "order": m["order"], "source_row_index": m["row_index"],
                             "question": ex["question"], "answer": ex["answer"], "gold": gsm8k_gold(ex["answer"]),
                             "source_sha256": _hash_row(ex), "source_file": files, "revision": revision,
                             "split_rows": len(ds)})
            write_jsonl(dest, rows)
        out[split] = read_jsonl(dest)
    return out


def gsm8k_gold(answer):
    return _norm_num(answer.split("####")[-1])


def load_all(root, data_dir):
    """Returns (train_pool, test_prompts). Each prompt: id, text, domain (math/short), workload, family, answer."""
    gsm = {s: read_jsonl(Path(data_dir) / f"gsm8k_{s}.jsonl") for s in ("train", "test")}
    sf = Path(root) / "data" / "short_form"
    s_train, s_test = read_jsonl(sf / "short_train.jsonl"), read_jsonl(sf / "short_test.jsonl")
    pool = [{"id": r["id"], "text": r["question"], "domain": "math", "workload": "math", "family": None,
             "answer": r["gold"]} for r in gsm["train"]]
    pool += [{"id": r["id"], "text": r["input"], "domain": "short", "workload": "train_template",
              "family": r["family"], "answer": r["answer"]} for r in s_train]
    test = [{"id": r["id"], "text": r["question"], "domain": "math", "workload": "math", "family": None,
             "answer": r["gold"]} for r in gsm["test"]]
    test += [{"id": r["id"], "text": r["input"], "domain": "short", "workload": r["split"], "family": r["family"],
              "answer": r["answer"]} for r in s_test]
    for j, p in enumerate(test):
        p["index"] = j                     # same order as the supplied bank script: GSM8K test, then short_test
    return pool, test


def chat_ids(tok, text):
    """Single user turn, default Qwen2.5 chat template (default system prompt), generation prompt appended."""
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
    return list(ids["input_ids"] if isinstance(ids, dict) else ids)


def template_record(tok):
    return {"format": "tok.apply_chat_template([{'role': 'user', 'content': <text>}], add_generation_prompt=True)",
            "rendered_example": tok.apply_chat_template([{"role": "user", "content": "<text>"}], tokenize=False,
                                                         add_generation_prompt=True),
            "eos_ids": list(C.EOS_IDS), "eos_scored": True, "temperature": C.TEMPERATURE, "top_p": C.TOP_P,
            "note": "identical for target, original draft and every trained draft (non-thinking chat format)"}


# ---------------------------------------------------------------------------------------------- scoring
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _norm_num(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return s
    return str(int(v)) if v == int(v) else str(v)


def extract_math(text):
    """\\boxed{...} if present (last one), otherwise the last number in the response; None if none found."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    cand = boxed[-1] if boxed else None
    if cand is not None:
        nums = _NUM.findall(cand)
        if nums:
            return _norm_num(nums[-1])
    nums = _NUM.findall(text)
    return _norm_num(nums[-1]) if nums else None


_FORMAT = {0: re.compile(r"^(January|February|March|April|May|June|July|August|September|October|November|December)$"),
           1: re.compile(r"^\d+$"), 2: re.compile(r"^[A-Z]{2}$")}


def score(prompt, text, termination):
    """Correctness and format flags for one response (math: extracted number == gold; short: exact match)."""
    if prompt["domain"] == "math":
        pred = extract_math(text)
        return {"pred": pred, "extractable": pred is not None, "correct": pred is not None and pred == prompt["answer"],
                "truncated": termination != "eos"}
    s = text.strip()
    return {"pred": s, "extractable": bool(s), "correct": s == prompt["answer"],
            "correct_relaxed": s.rstrip(".").strip().casefold() == prompt["answer"].casefold(),
            "format_compliant": bool(_FORMAT[prompt["family"]].match(s)), "truncated": termination != "eos"}


# ---------------------------------------------------------------------------------------------- schedules
def category_orders(pool, seed):
    """Fixed seeded permutation of each quota category (cycled; prompts are reused after exhaustion) [I2]."""
    out = {}
    for cat in ("math", "short"):
        ids = [p["id"] for p in pool if p["domain"] == cat]
        random.Random(f"PA4-T3-schedule:{seed}:{cat}").shuffle(ids)
        out[cat] = ids
    return out


def next_category(scored):
    """Category with the smaller completed fraction of its quota (ties -> math); None when both are full."""
    open_ = [c for c in ("math", "short") if scored[c] < C.QUOTA[c]]
    if not open_:
        return None
    return min(open_, key=lambda c: (scored[c] / C.QUOTA[c], c != "math"))


def dev_prompts(pool):
    """[I1] Seeded sample of training-pool prompts for checkpoint selection (never held-out prompts)."""
    rng = random.Random(f"PA4-T3-dev:{C.SEED}")
    out = []
    for cat in ("math", "short"):
        ids = sorted(p["id"] for p in pool if p["domain"] == cat)
        out += rng.sample(ids, C.DEV_N[cat])
    return out


def bank_positions(pid, bank, seq_len, bins=None):
    """Position rule of scripts/setup_data.py (seeded by prompt and bank); position p predicts response token p."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    positions = []
    for lo, hi, n in (bins or C.BANK_BINS):
        cand = list(range(lo, min(hi, seq_len) + 1))
        positions.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return positions


def position_bin(pos):
    for lo, hi in C.POSITION_BINS:
        if lo <= pos <= hi:
            return f"{lo}-{hi}"
    return "other"
