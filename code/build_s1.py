#!/usr/bin/env python3
"""
Paper S1 — build the per-event competitive-balance table.

Inputs (verified on disk 2026-06-22, see DATA_NOTES.md):
  data/processed/paper_a/event_scores_enriched.csv  (event_id,team_id,place,score,team_name,country,academic,parser_confidence)
  data/processed/paper_a/events_master.csv          (event_id,title,year,start,finish,weight,participants,format,onsite)
  data/processed/paper_a/event_scoreboard_audit.csv (event_id,parsed_rows,api_participants,abs_diff_rows,parser_status,...)

Output:
  paper/paper_s1_balance/derived/event_balance.csv   (one row per scored event, ~2,090)

Sample gate (L15 — CORRECTED): we keep ALL scored events and add a boolean column
`clean = (parser_status == 'ok')` (1,945 events). The MAIN analysis runs on clean events;
report clean-only vs full as a sensitivity. NEVER filter on abs_diff vs api_participants:
api_participants is the registration count and UNDERcounts the public scoreboard
(parsed_rows > api in ~92% of events). The HTML scoreboard is the FULLER record.

Run:  python3 paper/paper_s1_balance/build_s1.py
Deps: pandas, numpy  (no scipy/statsmodels needed for the build step)
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PROC = os.path.join(ROOT, "data", "processed", "paper_a")
OUT = os.path.join(os.path.dirname(__file__), "derived")
os.makedirs(OUT, exist_ok=True)


def gini(x):
    """Gini of a non-negative vector (zeros/negatives clipped to 0; reported separately)."""
    x = np.clip(np.asarray(x, float), 0, None)
    n = x.size
    s = x.sum()
    if n == 0 or s == 0:
        return np.nan
    xs = np.sort(x)
    idx = np.arange(1, n + 1)
    return (2.0 * np.sum(idx * xs)) / (n * s) - (n + 1.0) / n


def per_event(g):
    score = g["score"].to_numpy(float)
    place = g["place"].to_numpy(int)
    n = len(g)
    N = max(n, int(place.max()))            # denom for percentile (628 events have max_place>count)
    s = np.clip(score, 0, None)
    tot = s.sum()
    out = {"n_teams": n, "N_denom": N}

    # --- cardinal / score-based (SECONDARY: depends on the dynamic-scoring formula) ---
    out["score_gini"] = gini(score)
    if tot > 0:
        shares = s / tot
        hhi = float(np.sum(shares ** 2))
        srt = np.sort(s)[::-1]
        out["hhi"] = hhi
        out["eff_competitors"] = 1.0 / hhi if hhi > 0 else np.nan
        out["top1_share"] = float(srt[:1].sum() / tot)
        out["top5_share"] = float(srt[:5].sum() / tot)
        out["top10_share"] = float(srt[:10].sum() / tot)
    else:
        out.update(hhi=np.nan, eff_competitors=np.nan,
                   top1_share=np.nan, top5_share=np.nan, top10_share=np.nan)

    # --- scale-invariant / rank-local candidates (PRIMARY-estimand candidates; see OUTLINE §estimand) ---
    out["zero_score_rate"] = float((score <= 0).mean())   # participation depth, formula-robust
    srt_all = np.sort(score)[::-1]
    out["winner_margin"] = float((srt_all[0] - srt_all[1]) / srt_all[0]) if (len(srt_all) >= 2 and srt_all[0] > 0) else np.nan
    return pd.Series(out)


def main():
    print("Loading scores ...")
    sc = pd.read_csv(os.path.join(PROC, "event_scores_enriched.csv"),
                     usecols=["event_id", "place", "score"])
    print(f"  {len(sc):,} placement rows, {sc.event_id.nunique():,} events")

    print("Computing per-event balance metrics ...")
    bal = sc.groupby("event_id", sort=False).apply(per_event).reset_index()

    em = pd.read_csv(os.path.join(PROC, "events_master.csv"),
                     usecols=["event_id", "year", "format", "weight", "onsite", "start"])
    au = pd.read_csv(os.path.join(PROC, "event_scoreboard_audit.csv"),
                     usecols=["event_id", "parser_status", "parsed_rows", "api_participants"])

    df = bal.merge(em, on="event_id", how="left").merge(au, on="event_id", how="left")
    df["clean"] = (df["parser_status"] == "ok")
    df["log_field"] = np.log(df["n_teams"].clip(lower=1))
    df["log_weight"] = np.log(df["weight"].fillna(0) + 1.0)
    df["zero_weight"] = (df["weight"].fillna(0) == 0).astype(int)

    out_path = os.path.join(OUT, "event_balance.csv")
    df.to_csv(out_path, index=False)

    # ---- sanity report ----
    print("\n=== SANITY ===")
    print(f"events total           : {len(df):,}")
    print(f"events clean (ok)      : {int(df.clean.sum()):,}")
    print(f"score_gini mean (all)  : {df.score_gini.mean():.3f}  (clean: {df.loc[df.clean,'score_gini'].mean():.3f})")
    print(f"zero_score_rate mean   : {df.zero_score_rate.mean():.3f}")
    print(f"winner_margin mean     : {df.winner_margin.mean():.3f}")
    print(f"field size N>=10/20/50 : {(df.n_teams>=10).sum()}/{(df.n_teams>=20).sum()}/{(df.n_teams>=50).sum()}")
    print("format counts (clean)  :", df.loc[df.clean,'format'].value_counts().to_dict())
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
