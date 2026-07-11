#!/usr/bin/env python3
"""Paper S1 -- write a SHA-256 reproducibility manifest for inputs and key outputs."""
import os
import hashlib
import subprocess
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PROC = os.path.join(ROOT, "data", "processed", "paper_a")
DERIVED = os.path.join(HERE, "derived")

INPUTS = [
    os.path.join(PROC, "event_scores_enriched.csv"),
    os.path.join(PROC, "events_master.csv"),
    os.path.join(PROC, "event_scoreboard_audit.csv"),
]
OUTPUTS = [
    os.path.join(DERIVED, "event_balance.csv"),
    os.path.join(DERIVED, "results_s1.json"),
]
CODE = [os.path.join(HERE, f) for f in
        ("build_s1.py", "analyze_s1_full.py", "diagnose_s1.py", "make_repro_manifest.py")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()
    except Exception:
        return "UNKNOWN"


def block(title, paths):
    lines = [f"### {title}", "", "| file | bytes | sha256 |", "|---|---|---|"]
    for p in paths:
        if os.path.exists(p):
            rel = os.path.relpath(p, ROOT)
            lines.append(f"| `{rel}` | {os.path.getsize(p):,} | `{sha256(p)}` |")
        else:
            lines.append(f"| `{os.path.relpath(p, ROOT)}` | MISSING | - |")
    return "\n".join(lines) + "\n"


def main():
    commit = git("rev-parse", "HEAD")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    # snapshot date: mtime of the largest input table (collection snapshot proxy)
    snap = datetime.date.fromtimestamp(os.path.getmtime(INPUTS[0])).isoformat()
    out = os.path.join(DERIVED, "REPRODUCIBILITY.md")
    with open(out, "w") as f:
        f.write("# Paper S1 -- Reproducibility manifest\n\n")
        f.write(f"- Git commit: `{commit}` (branch `{branch}`)\n")
        f.write(f"- Input snapshot date (mtime of scores table): {snap}\n")
        f.write("- Pipeline: `build_s1.py` -> `event_balance.csv`; "
                "`analyze_s1_full.py` -> `results_s1.json` + figs/ + tables/. "
                "Deterministic given fixed seed (20260622).\n")
        f.write("- Environment: Python 3.13, numpy 2.3, pandas 2.3, scipy 1.18, "
                "statsmodels 0.14.6, matplotlib 3.10.\n\n")
        f.write(block("Input tables (public CTFtime collection pipeline)", INPUTS))
        f.write("\n" + block("Derived outputs", OUTPUTS))
        f.write("\n" + block("Analysis code", CODE))
        f.write("\n> Inputs come from a public CTFtime collection pipeline. "
                "The per-event balance table `event_balance.csv` is the new derived artifact "
                "introduced by this paper.\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
