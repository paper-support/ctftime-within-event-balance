#!/usr/bin/env python3
"""
Paper S1 — measure-diagnostics to inform the PRIMARY-estimand decision (OUTLINE/PLAN §2).

Questions answered:
  1. Distribution of every candidate measure on the main sample (is zero_score_rate degenerate?).
  2. Is a naive rank-Gini degenerate (ranks 1..N are uniform => Gini constant)? -> proves why we
     can't just "use a rank-based index"; the balance lives in the SCORE gaps.
  3. Spearman correlations among candidates: do the rule-robust (winner_margin, zero_score_rate)
     and cardinal (score_gini, hhi, top-k, eff_competitors) measures agree on the ordering?
  4. Concordance on the two headline contrasts (FORMAT and TIME): do winner_margin and score_gini
     tell the same story? If yes, the scoring-formula kill is neutralised.

Pure numpy/pandas. Reads derived/event_balance.csv (run build_s1.py first).
Run: python3 paper/paper_s1_balance/diagnose_s1.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DERIVED = os.path.join(HERE, "derived")
MIN_N = 10

CARD = ["score_gini", "hhi", "eff_competitors", "top1_share", "top5_share", "top10_share"]
ROBUST = ["winner_margin", "zero_score_rate"]
ALL = ROBUST + CARD


def spearman(a, b):
    a = pd.Series(a).rank()
    b = pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1])


def gini(x):
    x = np.clip(np.asarray(x, float), 0, None)
    n = x.size
    s = x.sum()
    if n == 0 or s == 0:
        return np.nan
    xs = np.sort(x)
    idx = np.arange(1, n + 1)
    return (2.0 * np.sum(idx * xs)) / (n * s) - (n + 1.0) / n


def main():
    df = pd.read_csv(os.path.join(DERIVED, "event_balance.csv"))
    m = df[df["clean"] & (df["n_teams"] >= MIN_N)].copy()
    print(f"main sample: {len(m):,} clean events, N>={MIN_N}\n")

    # 1. distributions
    print("=== 1. distribution of candidate measures (main sample) ===")
    desc = m[ALL].describe(percentiles=[.05, .25, .5, .75, .95]).T
    print(desc.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nzero_score_rate: share of events with ANY zero-score team = "
          f"{(m['zero_score_rate'] > 0).mean():.3f}; "
          f"share with >5% zero = {(m['zero_score_rate'] > 0.05).mean():.3f}")
    print(f"winner_margin:   share exactly 0 (tie at top) = {(m['winner_margin'] == 0).mean():.3f}; "
          f"NaN = {m['winner_margin'].isna().mean():.3f}")

    # 2. rank-Gini degeneracy proof
    print("\n=== 2. naive rank-Gini is degenerate (why we cannot 'just use ranks') ===")
    rank_ginis = []
    for N in [10, 25, 50, 100, 250, 1000]:
        # normalized rank score p = 1-(place-1)/(N-1), place=1..N  -> evenly spaced in [0,1]
        place = np.arange(1, N + 1)
        p = 1 - (place - 1) / (N - 1)
        rank_ginis.append((N, gini(p)))
    for N, g in rank_ginis:
        print(f"  N={N:5d}  Gini(rank-normalized p) = {g:.4f}   (-> ~1/3 regardless of event)")
    print("  => a full-field rank distribution carries NO event-specific balance signal;")
    print("     the competitive balance is in the SCORE gaps, not the rank ordering.")

    # 3. Spearman correlation matrix
    print("\n=== 3. Spearman rank-correlation among candidates (main sample) ===")
    sub = m[ALL].dropna()
    corr = pd.DataFrame(index=ALL, columns=ALL, dtype=float)
    for a in ALL:
        for b in ALL:
            corr.loc[a, b] = spearman(sub[a], sub[b])
    print(corr.to_string(float_format=lambda v: f"{v:+.2f}"))
    print(f"\nkey: rho(winner_margin, score_gini) = {spearman(sub['winner_margin'], sub['score_gini']):+.3f}")
    print(f"     rho(winner_margin, top1_share)  = {spearman(sub['winner_margin'], sub['top1_share']):+.3f}")
    print(f"     rho(score_gini, eff_competitors)= {spearman(sub['score_gini'], sub['eff_competitors']):+.3f}")

    # 4. concordance on the two headline contrasts
    print("\n=== 4a. FORMAT contrast — do robust & cardinal measures agree? ===")
    g = m.groupby("format")[["winner_margin", "score_gini", "top1_share", "eff_competitors", "zero_score_rate"]]
    print(g.mean().to_string(float_format=lambda v: f"{v:.4f}"))
    print("  (higher winner_margin / score_gini / top1_share = MORE lopsided;"
          " higher eff_competitors = MORE balanced)")

    print("\n=== 4b. TIME contrast — yearly means, robust vs cardinal ===")
    yt = m.groupby("year")[["winner_margin", "score_gini", "top1_share", "eff_competitors"]].mean()
    print(yt.to_string(float_format=lambda v: f"{v:.4f}"))

    # field-size relationship (the H3 claim) for the robust measure
    print("\n=== 4c. FIELD-SIZE relationship (quartiles of n_teams) ===")
    m["fsq"] = pd.qcut(m["n_teams"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    print(m.groupby("fsq", observed=True)[["n_teams", "winner_margin", "score_gini", "eff_competitors"]]
          .mean().to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== READ-OUT for the estimand decision ===")
    print("  - If winner_margin & score_gini are positively rank-correlated AND agree on the")
    print("    format ordering (AD<Jeopardy) and the time shape, then score_gini's patterns are")
    print("    NOT scoring-formula artefacts -> winner_margin = PRIMARY, score_gini = co-reported.")
    print("  - If zero_score_rate is near-degenerate, it cannot be a PRIMARY estimand.")


if __name__ == "__main__":
    main()
