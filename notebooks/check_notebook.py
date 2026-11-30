"""Pre-upload check for a Kaggle notebook: every code cell must parse as Python once IPython magics are removed.

    python notebooks/check_notebook.py notebooks/kaggle_task2.ipynb

Lines whose first non-blank character is `!` or `%` (shell / line magics) are replaced by `pass` (keeping the
indentation) before `ast.parse`, so a magic inside an `if` block does not leave an empty body. Exits non-zero
on the first problem.
"""
import ast
import json
import sys


def cell_source(cell):
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def strip_magics(src):
    out = []
    for line in src.split("\n"):
        body = line.lstrip()
        if body.startswith(("!", "%")):
            out.append(line[: len(line) - len(body)] + "pass")
        else:
            out.append(line)
    return "\n".join(out)


def check(path):
    nb = json.load(open(path, encoding="utf-8"))
    n = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = cell_source(cell)
        try:
            ast.parse(strip_magics(src))
        except SyntaxError as e:
            print(f"FAIL {path} cell {i}: {e.msg} (line {e.lineno}): {e.text!r}")
            print("---- cell source ----\n" + src)
            return 1
        n += 1
    print(f"OK {path}: {n} code cells parse")
    return 0


if __name__ == "__main__":
    sys.exit(max(check(p) for p in sys.argv[1:] or ["notebooks/kaggle_task2.ipynb"]))
