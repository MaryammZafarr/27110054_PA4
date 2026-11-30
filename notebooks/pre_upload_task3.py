"""Pre-upload routine for the Task 3 Kaggle run. Stops at the first failure; stages nothing unless all pass.

    python notebooks/pre_upload_task3.py --launch 1 --stage-dir <scratch>/kaggle_t3

1. regenerate notebooks/kaggle_task3.ipynb (make_kaggle_task3.py)
2. parse every code cell with magics replaced by `pass` (check_notebook.py)
3. parse every code cell with `!` / `%` lines dropped (the plain one-liner check)
4. CPU unit tests
5. stage <stage-dir>/code/ATML_PA4 (dataset) and <stage-dir>/kernel (notebook + kernel-metadata.json)
"""
import argparse
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle_task3.ipynb"
DATASET = {"title": "atml-pa4-task3-code", "id": "maryamzafarkhan/atml-pa4-task3-code",
           "licenses": [{"name": "CC0-1.0"}]}
KERNEL = {"id": "maryamzafarkhan/atml-pa4-task3", "title": "atml-pa4-task3", "code_file": "atml_pa4_task3.ipynb",
          "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
          "enable_internet": True, "dataset_sources": ["maryamzafarkhan/atml-pa4-task3-code"],
          "competition_sources": [], "kernel_sources": [], "model_sources": []}


def step(name, cmd):
    print(f"== {name}: {' '.join(map(str, cmd))}", flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        sys.exit(f"pre-upload check FAILED at: {name}")


def oneliner_check():
    nb = json.load(open(NB, encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse("\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("!", "%"))))
    print("OK one-liner check (magic lines dropped)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", type=int, default=1, choices=(1, 2))
    ap.add_argument("--stage-dir", required=True)
    ap.add_argument("--extra-dataset-sources", nargs="*", default=[])
    a = ap.parse_args()
    py = sys.executable
    step("generate notebook", [py, "notebooks/make_kaggle_task3.py", "--launch", str(a.launch)])
    step("check notebook cells", [py, "notebooks/check_notebook.py", str(NB)])
    try:
        oneliner_check()
    except SyntaxError as e:
        sys.exit(f"pre-upload check FAILED at: one-liner check ({e})")
    step("unit tests", [py, "-m", "unittest", "task3_speculative.tests.test_task3"])
    st = Path(a.stage_dir)
    if st.exists():
        shutil.rmtree(st)
    code = st / "code" / "ATML_PA4"
    shutil.copytree(ROOT / "task3_speculative", code / "task3_speculative",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("README.md", "requirements.txt", "TASK3_SPEC_CHECKLIST.md"):
        shutil.copy(ROOT / f, code / f)
    (code / "notebooks").mkdir(parents=True)
    for f in ("kaggle_task3.ipynb", "make_kaggle_task3.py", "check_notebook.py", "pre_upload_task3.py"):
        shutil.copy(ROOT / "notebooks" / f, code / "notebooks" / f)
    (code / "results" / "task1").mkdir(parents=True)
    shutil.copy(ROOT / "results" / "task1" / "local_source_revisions.json", code / "results" / "task1")
    (st / "code" / "dataset-metadata.json").write_text(json.dumps(DATASET, indent=2))
    (st / "kernel").mkdir()
    shutil.copy(NB, st / "kernel" / KERNEL["code_file"])
    k = dict(KERNEL, dataset_sources=KERNEL["dataset_sources"] + a.extra_dataset_sources)
    (st / "kernel" / "kernel-metadata.json").write_text(json.dumps(k, indent=2))
    print(f"== staged {st} (launch {a.launch}); all pre-upload checks passed")


if __name__ == "__main__":
    main()
