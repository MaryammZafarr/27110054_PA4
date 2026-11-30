"""Source specs, readers and number formatting used by make_numbers.py.

A *spec* says where a number lives:
  {'t': 'json',  'f': file, 'p': [key, ...]}                    JSON path
  {'t': 'csv',   'f': file, 'm': {col: value}, 'c': col[, 'pm': 0|1]}   first CSV row matching m; 'pm' splits "a±b"
  {'t': 'jsonl', 'f': file, 'm': {key: value}, 'p': [key, ...]}  first JSONL row matching m
  {'t': 'expr',  'e': python expression, 'a': {name: spec}}      arithmetic on other specs
Files are relative to the repository root. verify_numbers.py re-implements these readers independently.
"""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_cache = {}


def J(f, *p):
    return {"t": "json", "f": f, "p": list(p)}


def C(f, col, pm=None, str_=False, **m):
    s = {"t": "csv", "f": f, "m": {k.replace("__", "/"): v for k, v in m.items()}, "c": col}
    if str_:
        s["str"] = True
    if pm is not None:
        s["pm"] = pm
    return s


def CM(f, col, match, pm=None):
    s = {"t": "csv", "f": f, "m": dict(match), "c": col}
    if pm is not None:
        s["pm"] = pm
    return s


def JL(f, match, *p):
    return {"t": "jsonl", "f": f, "m": dict(match), "p": list(p)}


def X(e, **a):
    return {"t": "expr", "e": e, "a": a}


def _read(f, kind):
    key = (f, kind)
    if key not in _cache:
        path = ROOT / f
        if kind == "json":
            _cache[key] = json.loads(path.read_text(encoding="utf8"))
        elif kind == "csv":
            with open(path, newline="", encoding="utf8") as fh:
                _cache[key] = list(csv.DictReader(fh))
        else:
            _cache[key] = [json.loads(l) for l in path.read_text(encoding="utf8").splitlines() if l.strip()]
    return _cache[key]


def ev(s):
    t = s["t"]
    if t == "json":
        v = _read(s["f"], "json")
        for k in s["p"]:
            v = v[k]
        return v
    if t == "csv":
        rows = [r for r in _read(s["f"], "csv") if all(r[k] == v for k, v in s["m"].items())]
        if not rows:
            raise KeyError(f"no CSV row {s}")
        v = rows[0][s["c"]]
        if s.get("str"):
            return v
        if "pm" in s:
            v = v.split("±")[s["pm"]]
        return float(v)
    if t == "jsonl":
        rows = [r for r in _read(s["f"], "jsonl") if all(r.get(k) == v for k, v in s["m"].items())]
        if not rows:
            raise KeyError(f"no JSONL row {s}")
        v = rows[0]
        for k in s["p"]:
            v = v[k]
        return v
    if t == "expr":
        env = {k: ev(v) for k, v in s["a"].items()}
        return eval(s["e"], {"math": math, "min": min, "max": max, "abs": abs}, env)
    raise ValueError(t)


MINUS = r"\ensuremath{-}"


def tex_escape(t):
    """Escape LaTeX special characters in free text (e.g. model outputs)."""
    out = []
    for ch in t:
        out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(ch, ch))
    return "".join(out)


def _fixed(v, n, sign=False):
    txt = f"{v:.{n}f}"
    if float(txt) == 0:
        txt = txt.lstrip("-")  # never print "-0.00"
    if sign and not txt.startswith("-"):
        txt = "+" + txt
    return txt.replace("-", MINUS)


def fmt(v, code):
    """Format a value. Codes: f<n> fixed, s<n> signed fixed, pp<n>/spp<n> x100 (signed),
    int (thousands sep), mb<n> bytes->MB(1e6), sci<n> scientific, raw (as given), x<n> ratio."""
    if code == "raw":
        return str(v)
    if code.startswith("tex"):
        n = int(code[3:])
        t = " ".join(str(v).replace(r"\n", " ").split())
        if len(t) > n:
            t = t[:n].rstrip() + "..."
        return tex_escape(t)
    if code == "int":
        return f"{int(round(v)):,}".replace("-", MINUS)
    if code.startswith("spp"):
        return _fixed(v * 100, int(code[3:]), True)
    if code.startswith("pp"):
        return _fixed(v * 100, int(code[2:]))
    if code.startswith("mb"):
        return _fixed(v / 1e6, int(code[2:]))
    if code.startswith("sci"):
        n = int(code[3:])
        if v == 0:
            return "0"
        e = int(math.floor(math.log10(abs(v))))
        m = v / 10 ** e
        if round(abs(m), n) >= 10:
            m, e = m / 10, e + 1
        return f"\\ensuremath{{{_fixed(m, n).replace(MINUS, '-')}\\times10^{{{e}}}}}"
    if code.startswith("s"):
        return _fixed(v, int(code[1:]), True)
    if code.startswith("f"):
        return _fixed(v, int(code[1:]))
    if code.startswith("x"):
        return _fixed(v, int(code[1:]))
    raise ValueError(code)
