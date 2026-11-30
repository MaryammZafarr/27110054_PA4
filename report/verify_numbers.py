"""Independent check that every number in the report matches the saved result files.

It re-reads the source files with its own readers (it does not import make_numbers.py or numlib.py), then:
  1. recomputes every macro in numbers.tex from its recorded source spec;
  2. recomputes every generated table cell (tables/*.cells.json) and compares it with the text in tables/*.tex;
  3. recomputes report/derived/diagnostics.json from results/ (derive_diagnostics.py --check logic);
  4. checks that every macro used in sections/*.tex is defined, every \\ref has a \\label, every
     table/figure label is referenced, and the LaTeX log has no undefined references;
  5. lists literal digits left in the prose (design constants only) for manual review.

    python report/verify_numbers.py
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

REP = Path(__file__).resolve().parent
ROOT = REP.parent
MINUS = r"\ensuremath{-}"
_files = {}


def read(f, kind):
    if (f, kind) not in _files:
        p = ROOT / f
        if kind == "json":
            _files[(f, kind)] = json.loads(p.read_text(encoding="utf8"))
        elif kind == "csv":
            with open(p, newline="", encoding="utf8") as fh:
                _files[(f, kind)] = list(csv.DictReader(fh))
        else:
            _files[(f, kind)] = [json.loads(x) for x in p.read_text(encoding="utf8").splitlines() if x.strip()]
    return _files[(f, kind)]


def value(spec):
    t = spec["t"]
    if t == "json":
        v = read(spec["f"], "json")
        for k in spec["p"]:
            v = v[int(k)] if isinstance(v, list) else v[k]
        return v
    if t == "csv":
        hit = None
        for row in read(spec["f"], "csv"):
            if all(row[k] == want for k, want in spec["m"].items()):
                hit = row
                break
        if hit is None:
            raise LookupError(f"no row for {spec}")
        raw = hit[spec["c"]]
        if spec.get("str"):
            return raw
        if "pm" in spec:
            raw = raw.split("±")[spec["pm"]]
        return float(raw)
    if t == "jsonl":
        for row in read(spec["f"], "jsonl"):
            if all(row.get(k) == want for k, want in spec["m"].items()):
                v = row
                for k in spec["p"]:
                    v = v[k]
                return v
        raise LookupError(f"no row for {spec}")
    if t == "expr":
        env = {k: value(s) for k, s in spec["a"].items()}
        return eval(spec["e"], {"math": math, "min": min, "max": max, "abs": abs}, env)
    raise ValueError(t)


def fixed(v, n, signed=False):
    s = "%.*f" % (n, v)
    if float(s) == 0:
        s = s.lstrip("-")
    if signed and not s.startswith("-"):
        s = "+" + s
    return s.replace("-", MINUS)


def esc(t):
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
             "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(table.get(c, c) for c in t)


def render(v, code):
    if code == "raw":
        return str(v)
    if code.startswith("tex"):
        n = int(code[3:])
        t = " ".join(str(v).replace("\\n", " ").split())
        if len(t) > n:
            t = t[:n].rstrip() + "..."
        return esc(t)
    if code == "int":
        return "{:,}".format(int(round(v))).replace("-", MINUS)
    if code.startswith("spp"):
        return fixed(100 * v, int(code[3:]), True)
    if code.startswith("pp"):
        return fixed(100 * v, int(code[2:]))
    if code.startswith("mb"):
        return fixed(v / 1e6, int(code[2:]))
    if code.startswith("sci"):
        n = int(code[3:])
        if v == 0:
            return "0"
        e = int(math.floor(math.log10(abs(v))))
        m = v / 10 ** e
        if round(abs(m), n) >= 10:
            m, e = m / 10, e + 1
        return "\\ensuremath{%s\\times10^{%d}}" % ("%.*f" % (n, m) if float("%.*f" % (n, m)) != 0 else "0", e)
    if code[0] in "fx" and code[1:].isdigit():
        return fixed(v, int(code[1:]))
    if code[0] == "s" and code[1:].isdigit():
        return fixed(v, int(code[1:]), True)
    raise ValueError(code)


def main():
    problems, n_macro, n_cell = [], 0, 0
    # 1. macros
    reg = json.loads((REP / "numbers_registry.json").read_text(encoding="utf8"))
    tex = (REP / "numbers.tex").read_text(encoding="utf8")
    defined = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\\xspace\}", tex))
    for name, rec in reg.items():
        n_macro += 1
        try:
            want = render(value(rec["spec"]), rec["fmt"])
        except Exception as exc:  # noqa: BLE001
            problems.append(f"macro {name}: source error {exc}")
            continue
        if defined.get(name) != want:
            problems.append(f"macro {name}: numbers.tex has {defined.get(name)!r}, source gives {want!r}")
    if set(defined) != set(reg):
        problems.append(f"numbers.tex and registry disagree on macro set ({len(defined)} vs {len(reg)})")
    # 2. tables
    for cj in sorted((REP / "tables").glob("*.cells.json")):
        name = cj.name[:-len(".cells.json")]
        lines = (REP / "tables" / f"{name}.tex").read_text(encoding="utf8").splitlines()
        rows = {}
        for ln in lines:
            m = re.search(r" \\\\ %r(\d+)$", ln)
            if m:
                rows[int(m.group(1))] = ln[:m.start()].split(" & ")
        for c in json.loads(cj.read_text(encoding="utf8")):
            n_cell += 1
            try:
                want = c["tmpl"].format(*[render(value(p["spec"]), p["fmt"]) for p in c["parts"]])
            except Exception as exc:  # noqa: BLE001
                problems.append(f"table {name} r{c['row']}c{c['col']}: source error {exc}")
                continue
            got = rows.get(c["row"], [None] * 99)[c["col"]] if c["row"] in rows and c["col"] < len(rows[c["row"]]) else None
            if got != want:
                problems.append(f"table {name} r{c['row']}c{c['col']}: tex has {got!r}, source gives {want!r}")
    # 3. derived diagnostics
    sys.path.insert(0, str(REP))
    import derive_diagnostics  # recomputes from results/ only
    saved = json.loads((REP / "derived" / "diagnostics.json").read_text())
    fresh = derive_diagnostics.compute()
    n_derived = sum(len(v) for v in fresh.values())
    for t in fresh:
        for k, v in fresh[t].items():
            if saved.get(t, {}).get(k) != v:
                problems.append(f"derived {t}.{k}: saved {saved.get(t, {}).get(k)} vs recomputed {v}")
    # 4. LaTeX integrity
    secs = {p.name: p.read_text(encoding="utf8") for p in (REP / "sections").glob("*.tex")}
    alltex = "\n".join(secs.values()) + (REP / "main.tex").read_text(encoding="utf8")
    used = set(re.findall(r"\\(T[abc][A-Za-z]+)", alltex))
    for u in sorted(used - set(defined)):
        problems.append(f"undefined macro used: \\{u}")
    labels = set(re.findall(r"\\label\{([^}]+)\}", alltex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", alltex))
    for r in sorted(refs - labels):
        problems.append(f"\\ref without \\label: {r}")
    for lab in sorted(l for l in labels if l.startswith(("tab:", "fig:"))):
        if lab not in refs:
            problems.append(f"float never referenced: {lab}")
    log = REP / "main.log"
    if log.exists():
        lt = log.read_text(encoding="utf8", errors="replace")
        for pat in ["undefined references", "Citation `", "Reference `"]:
            if pat in lt:
                problems.append(f"LaTeX log contains '{pat}'")
    # 5. literal numbers left in prose (for manual review; not counted as mismatches)
    lit = []
    for fn, s in secs.items():
        if fn in ("appendix.tex",):
            continue
        body = re.sub(r"\\begin\{(table|figure)\}.*?\\end\{(table|figure)\}", "", s, flags=re.S)
        body = re.sub(r"\\(cite[pt]?|ref|label|input|includegraphics)\{[^}]*\}", "", body)
        body = re.sub(r"\\[A-Za-z]+", "", body)
        for m in re.finditer(r"(?<![A-Za-z])\d[\d,.]*", body):
            lit.append((fn, m.group(0), body[max(0, m.start() - 30):m.end() + 15].replace("\n", " ")))
    (REP / "literal_numbers.txt").write_text("\n".join(f"{a}\t{b}\t{c}" for a, b, c in lit), encoding="utf8")

    print(f"macros checked: {n_macro}; table cells checked: {n_cell}; derived values recomputed: {n_derived}")
    print(f"literal numbers left in prose (design constants, listed in literal_numbers.txt): {len(lit)}")
    print(f"MISMATCHES / PROBLEMS: {len(problems)}")
    for p in problems[:50]:
        print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
