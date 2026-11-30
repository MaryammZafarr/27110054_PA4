"""Loaders for the locked Task 1 files produced by `atml-pa4-datasets/scripts/setup_data.py --public`.

All files are read in their stored order; nothing is resampled here.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import torch


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


class Task1Data:
    """Holds every fixed Task 1 split. `root` is the cloned atml-pa4-datasets repo."""

    def __init__(self, root):
        self.root = Path(root)
        pub = self.root / "data" / "public_locked"
        self.calib_rows = read_jsonl(pub / "c4_calibration_locked.jsonl.gz")
        self.dev_rows = read_jsonl(pub / "c4_development_locked.jsonl.gz")
        self.wiki_windows = read_jsonl(pub / "wikitext2_test_windows_locked.jsonl.gz")
        self.c4_windows = read_jsonl(pub / "c4_validation_windows_locked.jsonl.gz")
        self.hellaswag = sorted(read_jsonl(pub / "hellaswag_val_locked.jsonl.gz"), key=lambda r: r["order"])
        lock = self.root / "data" / "local_source_revisions.json"
        self.revisions = json.loads(lock.read_text())["revisions"] if lock.exists() else {}
        self._checks()

    def _checks(self):
        assert len(self.calib_rows) == 128, len(self.calib_rows)
        assert len(self.dev_rows) == 32, len(self.dev_rows)
        for rows in (self.calib_rows, self.dev_rows):
            assert all(len(r["token_ids"]) == 512 for r in rows)
        cal = {r["source_row"] for r in self.calib_rows}
        dev = {r["source_row"] for r in self.dev_rows}
        assert not cal & dev, "calibration and development C4 rows overlap"
        for w in (self.wiki_windows, self.c4_windows):
            assert sum(x["scored_tokens"] for x in w) == 50000
        assert len(self.hellaswag) == 2000
        assert [r["order"] for r in self.hellaswag] == list(range(2000))

    @staticmethod
    def _stack(rows):
        return torch.tensor([r["token_ids"] for r in rows], dtype=torch.long)

    @property
    def calib_ids(self):
        return self._stack(self.calib_rows)

    @property
    def dev_ids(self):
        return self._stack(self.dev_rows)

    def manifest(self):
        """IDs actually used, saved with the results for reproducibility."""
        return {
            "calibration_c4_train_rows": [r["source_row"] for r in self.calib_rows],
            "development_c4_train_rows": [r["source_row"] for r in self.dev_rows],
            "wikitext2_windows": [(w["source_row"], w["token_offset"], w["scored_tokens"]) for w in self.wiki_windows],
            "c4_validation_windows": [(w["source_row"], w["token_offset"], w["scored_tokens"]) for w in self.c4_windows],
            "hellaswag_validation_rows": [r["source_row_index"] for r in self.hellaswag],
            "hellaswag_diagnostic_subset": "first 512 by `order`",
            "source_revisions": self.revisions,
        }
