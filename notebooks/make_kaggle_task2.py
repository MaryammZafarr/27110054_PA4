"""Generate notebooks/kaggle_task2.ipynb, then validate it with check_notebook.py.

    python notebooks/make_kaggle_task2.py [--launch 1|2]

Every cell is written as a list of single-line strings (one list item = one source line), so no Python string
literal in a cell can be split across lines by the generator. The script fails if any code cell does not parse.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_notebook import check  # noqa: E402

INTRO = [
    "# ATML PA4 - Task 2 (attention and context memory) on Kaggle",
    "",
    "**Settings:** Accelerator = GPU T4 (one GPU is used), Internet = On. Run with **Save Version -> Save & Run All**.",
    "",
    "* `LAUNCH = 1`: Part A (attention operators), Part B1/B2 (MQAR training + evaluation + resource sweep), "
    "Part C (KV cache), analysis.",
    "* `LAUNCH = 2`: C5 re-attempt of failed rows, K/V outlier diagnostic, Part B3 (intervention; needs `partB/b3_prediction.json`), analysis. Attach the launch-1 "
    "results as an input dataset so finished stages are skipped.",
    "",
    "Every stage saves its results and is skipped when re-run (benchmark rows, training runs and prompts resume "
    "individually).",
    "Task 2 needs **only the data bundled in the course repo** (MQAR test/dev files + generator, 180 KV prompts):",
    "`setup_data.py --public` (Task 1) and `--prefix-banks` (Task 3 only) are **not** needed.",
]

GPU = [
    "LAUNCH = {launch}   # 1 = A + B1/B2 + C ; 2 = C5 retry + K/V outlier diagnostic + B3 + analysis",
    "!nvidia-smi",
    "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))",
]

PIP = [
    "!pip install -q transformers==4.57.1 huggingface_hub==0.36.2",
    "import transformers, huggingface_hub; print(transformers.__version__, huggingface_hub.__version__)",
]

DATA = [
    "import os, shutil, glob, subprocess, tarfile, zipfile",
    "%cd /kaggle/working",
    "!git clone -q https://github.com/AbDu11aHHH/atml-pa4-datasets.git || true",
    "!cd atml-pa4-datasets && git rev-parse HEAD",
    "# locate the uploaded code (folder, or zip/tar archive) in /kaggle/input",
    "hits = glob.glob('/kaggle/input/**/task2_attention/run_task2.py', recursive=True)",
    "if not hits:",
    "    arcs = glob.glob('/kaggle/input/**/*.zip', recursive=True) + glob.glob('/kaggle/input/**/*.tar*', recursive=True)",
    "    print('archives:', arcs)",
    "    for a in arcs:",
    "        if a.endswith('.zip'):",
    "            zipfile.ZipFile(a).extractall('/kaggle/working/_code_extract')",
    "        else:",
    "            tarfile.open(a).extractall('/kaggle/working/_code_extract')",
    "    hits = glob.glob('/kaggle/working/_code_extract/**/task2_attention/run_task2.py', recursive=True)",
    "assert hits, 'task2_attention/run_task2.py not found under /kaggle/input'",
    "CODE_SRC = os.path.dirname(os.path.dirname(hits[0]))",
    "print('code source:', CODE_SRC, os.listdir(CODE_SRC))",
    "DATA = '/kaggle/working/atml-pa4-datasets'",
    "lock = DATA + '/data/local_source_revisions.json'",
    "if not os.path.exists(lock):   # reuse the Task 1 lock so the Instruct model commit is the same one",
    "    shutil.copy(CODE_SRC + '/results/task1/local_source_revisions.json', lock)",
    "print(open(lock).read())",
    "!cd atml-pa4-datasets && python scripts/validate_assets.py",
]

CODE = [
    "CODE_DIR = '/kaggle/working/ATML_PA4'",
    "if not os.path.exists(CODE_DIR):",
    "    shutil.copytree(CODE_SRC, CODE_DIR)",
    "%cd {CODE_DIR}",
    "test_cmd = 'set -o pipefail; python -m unittest task2_attention.tests.test_task2 2>&1 | tail -4'",
    "rc = subprocess.run(['bash', '-c', test_cmd]).returncode",
    "assert rc == 0, 'unit tests failed'",
]

RUN = [
    "OUT = '/kaggle/working/results/task2'",
    "# a previous launch's results: any input folder holding partB/runs (the archive layout may drop the results/task2 levels)",
     "prev = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/partB/runs', recursive=True)",
     "        if not p.startswith(CODE_SRC)]",
     "print('previous results found:', prev)",
     "if LAUNCH == 2:",
     "    assert prev, 'launch 2 needs the launch-1 results attached as an input dataset'",
     "    assert glob.glob(prev[0] + '/partB/b3_prediction.json'), 'partB/b3_prediction.json missing from the restored results'",
    "if prev and not os.path.exists(OUT):",
    "    shutil.copytree(prev[0], OUT)",
    "    os.system('chmod -R u+w ' + OUT)   # /kaggle/input is read-only; the restored copy must be writable",
    "    print('restored', prev[0])",
    "# Kaggle unpacks .gz files when it builds a dataset; the pipeline stores the prompts gzipped",
    "pj = OUT + '/partC/prompts.jsonl'",
    "if os.path.exists(pj) and not os.path.exists(pj + '.gz'):",
    "    subprocess.run(['gzip', pj], check=True)",
    "    print('re-compressed', pj)",
    "if LAUNCH == 2:",
    "    assert os.path.exists(pj + '.gz'), 'partC/prompts.jsonl.gz missing after restore'",
    "os.makedirs(OUT, exist_ok=True)",
    "ZIP_CMD = \"cd /kaggle/working && rm -f task2_results.zip && zip -qr task2_results.zip results -x 'results/task2/_cache/*'\"",
    "",
    "def run(stages):",
    "    cmd = ('set -o pipefail; cd ' + CODE_DIR + ' && python -m task2_attention.run_task2 --data-root ' + DATA",
    "           + ' --out ' + OUT + ' --stages ' + stages + ' 2>&1 | tee -a ' + OUT + '/run_log.txt')",
    "    rc = subprocess.run(['bash', '-c', cmd]).returncode",
    "    os.system(ZIP_CMD)",
    "    print('exit code', rc)",
    "    if rc != 0:",
    "        raise RuntimeError('stage failed - see the log above (fix, re-upload, re-run; finished stages are skipped)')",
]

GROUPS = [
    ["# Part A: correctness (errors, causality, edge cases, tile sweep, backends) and the benchmark  (~20 min)",
     "if LAUNCH == 1:", "    run('a_check,a_bench')"],
    ["# Part B: generator checks + 18 training streams, then 13 configs x 3 seeds of training  (~80-110 min)",
     "if LAUNCH == 1:", "    run('b_data,b_train')"],
    ["# Part B: test evaluation (all 9 cells), mask controls + post-hoc top-k, resources, reachability, sweep  (~10 min)",
     "if LAUNCH == 1:", "    run('b_eval,b_sweep')"],
    ["# Part C: prompt encoding, C1 validation, 180 prompts x 6 cache configurations, C5 codec benchmark  (~40-60 min)",
     "if LAUNCH == 1:", "    run('c_prep,c1,c_eval,c5_bench')"],
    ["# C5 rows that failed in launch 1 (re-attempted; the failed record is kept), the K/V outlier DIAGNOSTIC",
     "# (18 fixed prompts), then Part B3: development selection + 3 seeds (requires partB/b3_prediction.json)  (~25 min)",
     "if LAUNCH == 2:", "    run('c5_bench,c_outlier,b3_select,b3_train')"],
    ["# tables, bootstrap intervals, figures, qualitative cases (CPU)",
     "run('analysis')",
     "!ls {OUT}/tables {OUT}/figures",
     "!rm -rf {OUT}/_cache"],
]

DOWNLOAD = [
    "## 4. Download",
    "`/kaggle/working/task2_results.zip` (also `results/task2/` in the output) holds everything: `tables/`, "
    "`figures/`, `partA/`, `partB/runs/<run>/` (spec, training curves, dev curves, final checkpoint, per-query test "
    "predictions), `partC/` (per-prompt results, selections, scores, C1, C5), `environment.json`, `config.json`, "
    "`data_manifest.json`, `local_source_revisions.json`, `run_log.txt`.",
]


def lines_to_source(lines):
    for l in lines:
        assert "\n" not in l, f"embedded newline in a source line: {l!r}"
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def cell(kind, lines):
    c = {"cell_type": kind, "metadata": {}, "source": lines_to_source(lines)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build(launch):
    cells = [cell("markdown", INTRO), cell("code", [l.format(launch=launch) for l in GPU]), cell("code", PIP),
             cell("markdown", ["## 1. Course data repository (bundled Task 2 files) and the pinned model revision"]),
             cell("code", DATA),
             cell("markdown", ["## 2. Code (uploaded as a private Kaggle dataset) and CPU unit tests"]),
             cell("code", CODE),
             cell("markdown", ["## 3. Restore earlier results (if a previous launch's output is attached) and run "
                               "the stages"]),
             cell("code", RUN)] + [cell("code", g) for g in GROUPS] + [cell("markdown", DOWNLOAD)]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"},
                                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", type=int, default=1, choices=(1, 2))
    ap.add_argument("--out", default=str(HERE / "kaggle_task2.ipynb"))
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(build(a.launch), indent=1, ensure_ascii=False), encoding="utf-8")
    sys.exit(check(a.out))
