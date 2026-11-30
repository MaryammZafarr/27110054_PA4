"""Generate notebooks/kaggle_task3.ipynb, then validate it with check_notebook.py.

    python notebooks/make_kaggle_task3.py [--launch 1|2]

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
    "# ATML PA4 - Task 3 (policy distillation and speculative decoding) on Kaggle",
    "",
    "**Settings:** Accelerator = GPU T4 (one GPU is used), Internet = On. Run with **Save Version -> Save & Run All**.",
    "",
    "* `LAUNCH = 1`: setup + sampler validation (full-size Markov chi-square), teacher/original-draft banks, isolated costs, "
    "original-draft speculative benchmark, exact-speculative bank, teacher pool, dev bank, 4 distillation runs, "
    "checkpoints (final), merge check, analysis.",
    "* `LAUNCH = 2`: student banks, alignment metrics, distilled-draft speculative benchmarks, unmerged timing, "
    "standalone quality, analysis. Attach the launch-1 results as an input dataset (finished stages are skipped).",
    "",
    "Every stage saves its results and is skipped when re-run; distillation resumes from `resume.pt`.",
    "GSM8K rows are read from the locked `openai/gsm8k` parquet files; `setup_data.py --prefix-banks` is not run "
    "(it fails under transformers 4.57.1, see `checks/setup_data_prefix_banks.json`); its bank logic is reproduced "
    "in `task3_speculative/banks.py`.",
]

GPU = [
    "LAUNCH = {launch}   # 1 = sampler checks, banks, original benchmark, distillation ; 2 = banks/alignment/benchmarks of distilled drafts",
    "!nvidia-smi",
    "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))",
]

PIP = [
    "!pip install -q transformers==4.57.1 huggingface_hub==0.36.2",
    "import transformers, huggingface_hub, scipy, pyarrow; print(transformers.__version__, huggingface_hub.__version__, scipy.__version__, pyarrow.__version__)",
]

DATA = [
    "import os, shutil, glob, subprocess, tarfile, zipfile",
    "%cd /kaggle/working",
    "!git clone -q https://github.com/AbDu11aHHH/atml-pa4-datasets.git || true",
    "!cd atml-pa4-datasets && git rev-parse HEAD",
    "# locate the uploaded code (folder, or zip/tar archive) in /kaggle/input",
    "hits = glob.glob('/kaggle/input/**/task3_speculative/run_task3.py', recursive=True)",
    "if not hits:",
    "    arcs = glob.glob('/kaggle/input/**/*.zip', recursive=True) + glob.glob('/kaggle/input/**/*.tar*', recursive=True)",
    "    print('archives:', arcs)",
    "    for a in arcs:",
    "        if a.endswith('.zip'):",
    "            zipfile.ZipFile(a).extractall('/kaggle/working/_code_extract')",
    "        else:",
    "            tarfile.open(a).extractall('/kaggle/working/_code_extract')",
    "    hits = glob.glob('/kaggle/working/_code_extract/**/task3_speculative/run_task3.py', recursive=True)",
    "assert hits, 'task3_speculative/run_task3.py not found under /kaggle/input'",
    "CODE_SRC = os.path.dirname(os.path.dirname(hits[0]))",
    "print('code source:', CODE_SRC, os.listdir(CODE_SRC))",
    "DATA = '/kaggle/working/atml-pa4-datasets'",
    "lock = DATA + '/data/local_source_revisions.json'",
    "if not os.path.exists(lock):   # reuse the Task 1 lock so model and GSM8K commits are the same ones",
    "    shutil.copy(CODE_SRC + '/results/task1/local_source_revisions.json', lock)",
    "print(open(lock).read())",
    "!cd atml-pa4-datasets && python scripts/validate_assets.py",
]

CODE = [
    "CODE_DIR = '/kaggle/working/ATML_PA4'",
    "if not os.path.exists(CODE_DIR):",
    "    shutil.copytree(CODE_SRC, CODE_DIR)",
    "%cd {CODE_DIR}",
    "test_cmd = 'set -o pipefail; python -m unittest task3_speculative.tests.test_task3 2>&1 | tail -4'",
    "rc = subprocess.run(['bash', '-c', test_cmd]).returncode",
    "assert rc == 0, 'unit tests failed'",
]

RUN = [
    "OUT = '/kaggle/working/results/task3'",
    "# a previous launch's results: any input folder holding distill/teacher_pool* (the archive layout may drop levels)",
    "prev = [os.path.dirname(os.path.dirname(p)) for p in glob.glob('/kaggle/input/**/distill/teacher_pool*', recursive=True)",
    "        if not p.startswith(CODE_SRC)]",
    "print('previous results found:', prev)",
    "if LAUNCH == 2:",
    "    assert prev, 'launch 2 needs the launch-1 results attached as an input dataset'",
    "    assert glob.glob(prev[0] + '/distill/checkpoint_selection.json'), 'checkpoint_selection.json missing from the restored results'",
    "if prev and not os.path.exists(OUT):",
    "    shutil.copytree(prev[0], OUT)",
    "    os.system('chmod -R u+w ' + OUT)   # /kaggle/input is read-only; the restored copy must be writable",
    "    print('restored', prev[0])",
    "os.makedirs(OUT, exist_ok=True)",
    "ZIP_CMD = \"cd /kaggle/working && rm -f task3_results.zip && zip -qr task3_results.zip results -x 'results/task3/_cache/*'\"",
    "",
    "def run(stages):",
    "    cmd = ('set -o pipefail; cd ' + CODE_DIR + ' && python -m task3_speculative.run_task3 --data-root ' + DATA",
    "           + ' --out ' + OUT + ' --stages ' + stages + ' 2>&1 | tee -a ' + OUT + '/run_log.txt')",
    "    rc = subprocess.run(['bash', '-c', cmd]).returncode",
    "    os.system(ZIP_CMD)",
    "    print('exit code', rc)",
    "    if rc != 0:",
    "        raise RuntimeError('stage failed - see the log above (fix, re-upload, re-run; finished stages are skipped)')",
]

GROUPS = [
    ["# Launch 1: data, tokenizer/template checks, full-size Markov chi-square, cache checks, banks (i)/(ii), costs  (~35 min)",
     "if LAUNCH == 1:", "    run('setup,sampler_check,banks,costs')"],
    ["# Launch 1: original-draft speculative benchmark (120 prompts x gamma 2,4 x 2 reps + fixed-64), bank (iii)  (~40 min)",
     "if LAUNCH == 1:", "    run('spec_original,spec_bank')"],
    ["# Launch 1: teacher pool, dev bank, 4 distillation runs (resumable), final checkpoints + dev diagnostic, merges  (~90 min)",
     "if LAUNCH == 1:", "    run('teacher_pool,dev_bank,distill,select,merge')"],
    ["# Launch 2: own-student banks and common-prefix alignment on all 7 banks  (~30 min)",
     "if LAUNCH == 2:", "    run('student_banks,align')"],
    ["# Launch 2: speculative benchmarks of the 4 merged drafts, unmerged-adapter timing, standalone quality  (~2.5 h)",
     "if LAUNCH == 2:", "    run('spec_distilled,unmerged,quality')"],
    ["# tables, bootstrap intervals, figures, qualitative cases (CPU)",
     "run('analysis')",
     "!ls {OUT}/tables {OUT}/figures",
     "!rm -rf {OUT}/_cache"],
]

DOWNLOAD = [
    "## 4. Download",
    "`/kaggle/working/task3_results.zip` (also `results/task3/` in the output) holds everything: `checks/`, `banks/`, "
    "`distill/<run>/` (presentations, train log, adapters, resume state), `spec/` (per-prompt rows and per-round logs), "
    "`align/`, `quality/`, `tables/`, `figures/`, `environment.json`, `config.json`, `data_manifest.json`, `run_log.txt`.",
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
             cell("markdown", ["## 1. Course data repository and the pinned revisions"]),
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
    ap.add_argument("--out", default=str(HERE / "kaggle_task3.ipynb"))
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(build(a.launch), indent=1, ensure_ascii=False), encoding="utf-8")
    sys.exit(check(a.out))
