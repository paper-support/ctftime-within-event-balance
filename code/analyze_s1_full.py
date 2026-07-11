#!/usr/bin/env python3
"""
Paper S1 -- full analysis engine (two-dimensional co-primary design).

Estimand decision (DECIDED 2026-06-22, see OUTLINE Section 4):
  Within-event competitive balance is TWO-DIMENSIONAL. The two co-primary measures are
  statistically orthogonal (Spearman rho = +0.005) and reverse sign on BOTH format and
  field size, so they cannot be collapsed into one index.
    CO-PRIMARY 1  winner_margin = (s1-s2)/s1   -- top-concentration, scale-invariant, rank-local
    CO-PRIMARY 2  score_gini                    -- whole-distribution inequality, cardinal (caveated)
  Secondary (cardinal cluster, |rho|~0.97): hhi, eff_competitors=1/HHI, top{1,5,10}_share.
  Dropped: zero_score_rate (degenerate: only 2.3% of events have any zero-score team).

This module produces every number, table and figure for the manuscript:
  derived/results_s1.json         all scalar results (single source of truth for the prose)
  derived/tables/*.md, *.tex      T1 sample, T2 trend models, T3 Oaxaca, robustness tables
  derived/figs/*.png              F1 trends, F2 format, F3 field-size, F4 Oaxaca, F5 orthogonality

Inference:
  - Unit of analysis is the EVENT (one row each), so cluster-by-event reduces to
    heteroskedasticity-robust SE; we report HC1 throughout and say so honestly.
  - Trend curves use a natural cubic regression spline cr(year, df=5) carried in OLS,
    so we get the GAM-style smooth AND HC1 inference in one model.
  - Yearly means carry within-year event-resampling bootstrap CIs (B=2000).

Deps: numpy, pandas, scipy, statsmodels, matplotlib, patsy.
Run:  python3 paper/paper_s1_balance/analyze_s1_full.py
"""
import os
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DERIVED = os.path.join(HERE, "derived")
FIGS = os.path.join(DERIVED, "figs")
TABLES = os.path.join(DERIVED, "tables")
for d in (FIGS, TABLES):
    os.makedirs(d, exist_ok=True)

MIN_N = 10
BOOT = 2000
SEED = 20260622
CO_PRIMARY = ["winner_margin", "score_gini"]
SECONDARY = ["top1_share", "top5_share", "top10_share", "hhi", "eff_competitors"]
EARLY = (2011, 2015)
LATE = (2021, 2025)             # excludes partial 2026 by construction
R = {}                          # results dict -> results_s1.json


# ----------------------------------------------------------------------------- helpers
def gini(x):
    x = np.clip(np.asarray(x, float), 0, None)
    n = x.size
    s = x.sum()
    if n == 0 or s == 0:
        return np.nan
    xs = np.sort(x)
    idx = np.arange(1, n + 1)
    return (2.0 * np.sum(idx * xs)) / (n * s) - (n + 1.0) / n


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[m], b[m]).statistic)


def load(sample="main"):
    """sample in {'main','full','main_no2026'}; returns event-level df with model columns."""
    df = pd.read_csv(os.path.join(DERIVED, "event_balance.csv"))
    df["log_field"] = np.log(df["n_teams"].clip(lower=1))
    df["log_weight"] = np.log(df["weight"].fillna(0) + 1.0)
    df["year_c"] = df["year"] - df["year"].mean()
    base = df["n_teams"] >= MIN_N
    if sample == "main":
        df = df[df["clean"] & base]
    elif sample == "full":
        df = df[base]
    elif sample == "main_no2026":
        df = df[df["clean"] & base & (df["year"] < 2026)]
    return df.copy()


def fit_trend(df, outcome, spline=True):
    """OLS with HC1 robust SE; cr(year) spline + format + log_field + log_weight + onsite."""
    d = df.dropna(subset=[outcome, "log_field", "log_weight", "onsite", "format", "year"]).copy()
    yr = "cr(year, df=5)" if spline else "year_c"
    f = f"{outcome} ~ {yr} + log_field + log_weight + onsite + C(format, Treatment('Jeopardy'))"
    res = smf.ols(f, data=d).fit(cov_type="HC1")
    return res, d


def linear_coef_table(df, outcome):
    """Parametric (linear-year) model for the readable coefficient table (T2)."""
    d = df.dropna(subset=[outcome, "log_field", "log_weight", "onsite", "format", "year"]).copy()
    f = f"{outcome} ~ year_c + log_field + log_weight + onsite + C(format, Treatment('Jeopardy'))"
    return smf.ols(f, data=d).fit(cov_type="HC1"), d


# ----------------------------------------------------------------------------- 1. multidimensionality
def multidimensionality(df):
    print("\n=== 1. MULTIDIMENSIONALITY (headline) ===")
    cols = CO_PRIMARY + SECONDARY
    sub = df[cols].dropna()
    corr = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            corr.loc[a, b] = spearman(sub[a].to_numpy(), sub[b].to_numpy())
    R["spearman_matrix"] = corr.round(4).to_dict()
    R["rho_winnermargin_gini"] = spearman(sub["winner_margin"].to_numpy(), sub["score_gini"].to_numpy())
    print(f"rho(winner_margin, score_gini) = {R['rho_winnermargin_gini']:+.4f}")
    print(corr.round(2).to_string())

    # opposite-sign confirmation from HC1 linear models
    R["coef_models"] = {}
    for out in CO_PRIMARY + ["top1_share", "eff_competitors"]:
        res, _ = linear_coef_table(df, out)
        R["coef_models"][out] = {
            k: {"b": float(res.params[k]), "se": float(res.bse[k]),
                "z": float(res.tvalues[k]), "p": float(res.pvalues[k])}
            for k in res.params.index
        }
        R["coef_models"][out]["_r2"] = float(res.rsquared)
        R["coef_models"][out]["_n"] = int(res.nobs)
    return corr


# ----------------------------------------------------------------------------- 2. descriptive trends + bootstrap
def yearly_bootstrap(df, outcome, rng):
    out = {}
    for y, sub in df.groupby("year"):
        v = sub[outcome].dropna().to_numpy(float)
        if len(v) == 0:
            continue
        bs = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(BOOT)])
        out[int(y)] = {"mean": float(v.mean()), "median": float(np.median(v)),
                       "n": int(len(v)), "lo": float(np.percentile(bs, 2.5)),
                       "hi": float(np.percentile(bs, 97.5))}
    return out


def descriptive(df):
    print("\n=== 2. DESCRIPTIVE TRENDS + bootstrap ===")
    rng = np.random.default_rng(SEED)
    R["yearly"] = {}
    for out in CO_PRIMARY + SECONDARY:
        R["yearly"][out] = yearly_bootstrap(df, out, rng)
    # format means + bootstrap (events resampled within format)
    R["by_format"] = {}
    for out in CO_PRIMARY + SECONDARY + ["zero_score_rate"]:
        R["by_format"][out] = {}
        for fmt, sub in df.groupby("format"):
            v = sub[out].dropna().to_numpy(float)
            bs = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(BOOT)])
            R["by_format"][out][fmt] = {"mean": float(v.mean()), "n": int(len(v)),
                                        "lo": float(np.percentile(bs, 2.5)),
                                        "hi": float(np.percentile(bs, 97.5))}
    for out in CO_PRIMARY:
        print(f"  {out}: by format ->",
              {f: round(R['by_format'][out][f]['mean'], 3) for f in R['by_format'][out]})
    # field-size quartiles
    dd = df.copy()
    dd["fsq"] = pd.qcut(dd["n_teams"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    R["by_fieldquartile"] = (dd.groupby("fsq", observed=True)[["n_teams"] + CO_PRIMARY + ["eff_competitors"]]
                             .mean().round(4).to_dict("index"))
    R["by_fieldquartile"] = {str(k): {kk: float(vv) for kk, vv in v.items()}
                             for k, v in R["by_fieldquartile"].items()}


# ----------------------------------------------------------------------------- 3. trend models (spline) + GAM curve
def trend_models(df):
    print("\n=== 3. TREND MODELS (cr-spline + HC1) ===")
    R["trend_spline"] = {}
    R["gam_curve"] = {}
    for out in CO_PRIMARY:
        res, d = fit_trend(df, out, spline=True)
        # joint Wald test that the spline (year) terms are all zero -> is there ANY year structure?
        spline_terms = [c for c in res.params.index if c.startswith("cr(year")]
        wald = res.wald_test(np.eye(len(res.params))[[list(res.params.index).index(c) for c in spline_terms]],
                             scalar=True)
        R["trend_spline"][out] = {
            "r2": float(res.rsquared), "n": int(res.nobs),
            "year_wald_F": float(wald.statistic), "year_wald_p": float(wald.pvalue),
            "params": {k: float(res.params[k]) for k in res.params.index},
        }
        print(f"  {out}: R2={res.rsquared:.3f}  year-spline joint Wald F={wald.statistic:.2f} p={wald.pvalue:.2e}")
        # predicted smooth over year grid at covariate means / modal format
        grid = pd.DataFrame({"year": np.arange(d["year"].min(), d["year"].max() + 1)})
        grid["log_field"] = d["log_field"].mean()
        grid["log_weight"] = d["log_weight"].mean()
        grid["onsite"] = 0
        grid["format"] = "Jeopardy"
        pred = res.get_prediction(grid).summary_frame(alpha=0.05)
        R["gam_curve"][out] = {"year": grid["year"].tolist(),
                               "fit": pred["mean"].tolist(),
                               "lo": pred["mean_ci_lower"].tolist(),
                               "hi": pred["mean_ci_upper"].tolist()}


# ----------------------------------------------------------------------------- 4. Oaxaca-Blinder + DFL
def oaxaca_blinder(df, outcome, early=EARLY, late=LATE):
    """Threefold + twofold(pooled) decomposition of late-mean minus early-mean."""
    d = df.dropna(subset=[outcome, "log_field", "log_weight", "onsite", "format"]).copy()
    dE = d[d.year.between(*early)]
    dL = d[d.year.between(*late)]
    # shared design matrix (align format dummies across both groups)
    X = pd.get_dummies(d["format"], prefix="fmt", drop_first=True).astype(float)
    Xcols = ["log_field", "log_weight", "onsite"] + X.columns.tolist()
    d = pd.concat([d[["year", outcome, "log_field", "log_weight", "onsite"]], X], axis=1)

    def design(sub):
        M = sub[Xcols].to_numpy(float)
        M = np.column_stack([np.ones(len(M)), M])
        return M, sub[outcome].to_numpy(float)

    sE, sL = d[d.year.between(*early)], d[d.year.between(*late)]
    XE, yE = design(sE)
    XL, yL = design(sL)
    bE = np.linalg.lstsq(XE, yE, rcond=None)[0]
    bL = np.linalg.lstsq(XL, yL, rcond=None)[0]
    bP = np.linalg.lstsq(np.vstack([XE, XL]), np.concatenate([yE, yL]), rcond=None)[0]
    mE, mL = XE.mean(0), XL.mean(0)
    dmean = yL.mean() - yE.mean()
    # threefold
    endow = float((mL - mE) @ bE)              # composition (endowments)
    coef = float(mE @ (bL - bE))               # structure (coefficients)
    inter = float((mL - mE) @ (bL - bE))       # interaction
    # twofold (pooled reference coefficients)
    comp2 = float((mL - mE) @ bP)              # explained / composition
    struct2 = float(mE @ (bP - bE) + mL @ (bL - bP))  # unexplained / structure
    # field-size-only composition contribution (threefold endowment attributable to log_field)
    fidx = 1 + Xcols.index("log_field")
    endow_field = float((mL[fidx] - mE[fidx]) * bE[fidx])
    # a percentage decomposition is only meaningful when the NET change is non-trivial
    # relative to its offsetting components; otherwise report levels, not shares.
    net_negligible = bool(abs(dmean) < 0.25 * max(abs(endow), abs(coef)))
    return {
        "outcome": outcome, "early": early, "late": late,
        "mean_early": float(yE.mean()), "mean_late": float(yL.mean()),
        "delta": float(dmean), "n_early": int(len(yE)), "n_late": int(len(yL)),
        "endowments": endow, "coefficients": coef, "interaction": inter,
        "composition_pooled": comp2, "structure_pooled": struct2,
        "net_negligible": net_negligible,
        "composition_share": (None if net_negligible else float(endow / dmean)),
        "composition_share_pooled": (None if net_negligible else float(comp2 / dmean)),
        "endow_field_only": endow_field,
        "endow_field_share": (None if net_negligible else float(endow_field / dmean)),
    }


def dfl_reweight(df, outcome, early=EARLY, late=LATE):
    """DiNardo-Fortin-Lemieux: reweight EARLY events to LATE covariate distribution.
    Counterfactual early mean isolates the composition (covariate-shift) contribution."""
    d = df.dropna(subset=[outcome, "log_field", "log_weight", "onsite", "format"]).copy()
    d = d[d.year.between(early[0], early[1]) | d.year.between(late[0], late[1])].copy()
    d["late"] = d.year.between(*late).astype(int)
    Xf = "late ~ log_field + log_weight + onsite + C(format, Treatment('Jeopardy'))"
    p = smf.logit(Xf, data=d).fit(disp=0).predict(d)
    p = p.clip(1e-4, 1 - 1e-4)
    dE = d[d.late == 0].copy()
    pe = p[d.late == 0]
    w = (pe / (1 - pe))                         # odds reweight -> late covariate distribution
    w = w / w.mean()
    m_early = float(np.average(dE[outcome], weights=np.ones(len(dE))))
    m_cf = float(np.average(dE[outcome], weights=w))   # early outcomes, late covariates
    m_late = float(d[d.late == 1][outcome].mean())
    delta = m_late - m_early
    comp = m_cf - m_early                        # explained by covariate shift
    return {"outcome": outcome, "mean_early": m_early, "mean_late": m_late,
            "counterfactual_early_at_late_X": m_cf, "delta": delta,
            "composition_dfl": comp,
            "composition_share_dfl": float(comp / delta) if delta else np.nan}


def decomposition(df):
    print("\n=== 4. OAXACA-BLINDER + DFL decomposition (early %s vs late %s) ===" % (EARLY, LATE))
    R["oaxaca"] = {}
    R["dfl"] = {}
    for out in CO_PRIMARY:
        ob = oaxaca_blinder(df, out)
        dfl = dfl_reweight(df, out)
        if ob["net_negligible"]:
            dfl["composition_share_dfl"] = None
        R["oaxaca"][out] = ob
        R["dfl"][out] = dfl
        if ob["net_negligible"]:
            print(f"  {out}: delta={ob['delta']:+.4f} (NEGLIGIBLE net change) -> report levels: "
                  f"composition={ob['endowments']:+.4f}, structure={ob['coefficients']:+.4f} "
                  f"(offsetting; field-size composition pressure {ob['endow_field_only']:+.4f})")
        else:
            print(f"  {out}: delta={ob['delta']:+.4f}  "
                  f"composition(3fold endow)={ob['endowments']:+.4f} "
                  f"({100*ob['composition_share']:.0f}%)  "
                  f"field-only={ob['endow_field_only']:+.4f} ({100*ob['endow_field_share']:.0f}%)  "
                  f"| DFL comp share={100*dfl['composition_share_dfl']:.0f}%")


# ----------------------------------------------------------------------------- 5. robustness
def leave_top_team_out(main_ids):
    """Recompute score_gini & winner_margin per event after dropping the rank-1 team."""
    sc = pd.read_csv(os.path.join(ROOT, "data", "processed", "paper_a", "event_scores_enriched.csv"),
                     usecols=["event_id", "place", "score"])
    sc = sc[sc.event_id.isin(main_ids)]
    rows = []
    for eid, sub in sc.groupby("event_id"):
        s_sorted = sub.sort_values("place")["score"].to_numpy(float)
        g_full = gini(s_sorted)
        g_drop = gini(s_sorted[1:])
        wm_full = (s_sorted[0] - s_sorted[1]) / s_sorted[0] if (len(s_sorted) >= 2 and s_sorted[0] > 0) else np.nan
        wm_drop = (s_sorted[1] - s_sorted[2]) / s_sorted[1] if (len(s_sorted) >= 3 and s_sorted[1] > 0) else np.nan
        rows.append((eid, g_full, g_drop, wm_full, wm_drop))
    c = pd.DataFrame(rows, columns=["event_id", "gini_full", "gini_drop", "wm_full", "wm_drop"]).dropna()
    return {
        "n": int(len(c)),
        "gini_full_mean": float(c.gini_full.mean()), "gini_drop_mean": float(c.gini_drop.mean()),
        "gini_mean_shift": float((c.gini_drop - c.gini_full).mean()),
        "gini_corr": float(c.gini_full.corr(c.gini_drop)),
        "wm_full_mean": float(c.wm_full.mean()), "wm_drop_mean": float(c.wm_drop.mean()),
        "wm_corr": float(c.wm_full.corr(c.wm_drop)),
    }


def field_stratified_trend(df):
    """Linear year slope within field-size strata: is the trend an artifact of mega-events?"""
    out = {}
    dd = df.copy()
    dd["stratum"] = pd.cut(dd["n_teams"], [9, 50, 200, 10**7],
                           labels=["10-50", "51-200", "200+"])
    for out_name in CO_PRIMARY:
        out[out_name] = {}
        for st, sub in dd.groupby("stratum", observed=True):
            s = sub.dropna(subset=[out_name])
            if len(s) < 30:
                continue
            res = smf.ols(f"{out_name} ~ year_c", data=s).fit(cov_type="HC1")
            out[out_name][str(st)] = {"slope": float(res.params["year_c"]),
                                      "se": float(res.bse["year_c"]),
                                      "p": float(res.pvalues["year_c"]), "n": int(res.nobs)}
    return out


def gini_excluding_zeroscore(main_ids):
    """Recompute score_gini after dropping zero-score teams; compare to with-zeros."""
    sc = pd.read_csv(os.path.join(ROOT, "data", "processed", "paper_a", "event_scores_enriched.csv"),
                     usecols=["event_id", "score"])
    sc = sc[sc.event_id.isin(main_ids)]
    rows = []
    for eid, sub in sc.groupby("event_id"):
        s = sub["score"].to_numpy(float)
        rows.append((eid, gini(s), gini(s[s > 0])))
    c = pd.DataFrame(rows, columns=["event_id", "gini_with", "gini_without"]).dropna()
    return {"n": int(len(c)), "gini_with_mean": float(c.gini_with.mean()),
            "gini_without_mean": float(c.gini_without.mean()),
            "mean_shift": float((c.gini_without - c.gini_with).mean()),
            "corr": float(c.gini_with.corr(c.gini_without))}


def tail_diagnostics(main_ids, df_main):
    """Direct evidence that score_gini is driven by the LOW-scoring tail, not the winner:
    per-event bottom-50% score share, share of teams below 10% of the winner, and a
    bottom-decile-trimmed Gini; report their association with score_gini and field size."""
    sc = pd.read_csv(os.path.join(ROOT, "data", "processed", "paper_a", "event_scores_enriched.csv"),
                     usecols=["event_id", "score"])
    sc = sc[sc.event_id.isin(main_ids)]
    rows = []
    for eid, sub in sc.groupby("event_id"):
        s = np.sort(np.clip(sub["score"].to_numpy(float), 0, None))[::-1]   # descending
        n = len(s); tot = s.sum()
        if n < 4 or tot <= 0 or s[0] <= 0:
            continue
        bottom50 = float(s[n // 2:].sum() / tot)                # share held by bottom 50% of teams
        below10 = float((s < 0.10 * s[0]).mean())               # fraction scoring <10% of winner
        k = int(np.floor(0.10 * n))
        gini_trim10 = gini(s[:n - k]) if k > 0 else gini(s)     # Gini after trimming bottom decile
        rows.append((eid, bottom50, below10, gini_trim10))
    c = pd.DataFrame(rows, columns=["event_id", "bottom50_share", "below10_share", "gini_trim10"]).dropna()
    c.to_csv(os.path.join(DERIVED, "tail_per_event.csv"), index=False)   # for the scissors figure
    j = c.merge(df_main[["event_id", "score_gini", "n_teams", "log_field"]], on="event_id")
    rr = smf.ols("below10_share ~ log_field", data=j).fit(cov_type="HC1")
    return {
        "n": int(len(c)),
        "bottom50_share_mean": float(c.bottom50_share.mean()),
        "below10_share_mean": float(c.below10_share.mean()),
        "gini_trim10_mean": float(c.gini_trim10.mean()),
        "corr_gini_below10": float(j.score_gini.corr(j.below10_share)),     # expect strongly +
        "corr_gini_bottom50": float(j.score_gini.corr(j.bottom50_share)),   # expect strongly -
        "below10_logfield_slope": float(rr.params["log_field"]),            # bigger fields -> longer tail
        "below10_logfield_z": float(rr.tvalues["log_field"]),
    }


def finite_n_gini(df_main):
    """Deltas-style finite-N normalization: the conventional Gini is bounded above by (n-1)/n,
    mechanically attenuating small fields. Rescale G' = nG/(n-1) and re-check the field-size
    result and the format contrast (guards against the finite-field upper-bound artifact)."""
    d = df_main.dropna(subset=["score_gini", "log_field", "log_weight", "onsite", "format"]).copy()
    d["gini_fn"] = d["score_gini"] * d["n_teams"] / (d["n_teams"] - 1.0)
    f = "{} ~ year_c + log_field + log_weight + onsite + C(format, Treatment('Jeopardy'))"
    raw = smf.ols(f.format("score_gini"), data=d).fit(cov_type="HC1")
    fn = smf.ols(f.format("gini_fn"), data=d).fit(cov_type="HC1")
    ad_raw = float(d[d.format == "Attack-Defense"].score_gini.mean() - d[d.format == "Jeopardy"].score_gini.mean())
    ad_fn = float(d[d.format == "Attack-Defense"].gini_fn.mean() - d[d.format == "Jeopardy"].gini_fn.mean())
    return {"log_field_raw": float(raw.params["log_field"]), "log_field_fn": float(fn.params["log_field"]),
            "log_field_fn_z": float(fn.tvalues["log_field"]),
            "retained_pct": float(100 * fn.params["log_field"] / raw.params["log_field"]),
            "ad_gap_raw": ad_raw, "ad_gap_fn": ad_fn}


def winner_tie_robustness(df_main):
    """winner_margin has a point mass at 0 from EXACT top ties (not censoring). Report tie rates
    and re-fit on positive-margin events only (a two-part view); the format/field signs should
    hold. Also model the tie indicator (bigger fields -> more top ties?)."""
    d = df_main.dropna(subset=["winner_margin", "log_field", "log_weight", "onsite", "format"]).copy()
    d["tie"] = (d["winner_margin"] == 0).astype(int)
    AD = "C(format, Treatment('Jeopardy'))[T.Attack-Defense]"
    f = "winner_margin ~ year_c + log_field + log_weight + onsite + C(format, Treatment('Jeopardy'))"
    full = smf.ols(f, data=d).fit(cov_type="HC1")
    pos = smf.ols(f, data=d[d["winner_margin"] > 0]).fit(cov_type="HC1")
    lg = smf.logit("tie ~ year_c + log_field + log_weight + onsite + C(format, Treatment('Jeopardy'))",
                   data=d).fit(disp=0)
    return {
        "tie_rate_overall": float(d["tie"].mean()),
        "tie_rate_by_format": {k: float(g["tie"].mean()) for k, g in d.groupby("format")},
        "full": {"AD": float(full.params[AD]), "log_field": float(full.params["log_field"]),
                 "n": int(full.nobs)},
        "positive_only": {"AD": float(pos.params[AD]), "log_field": float(pos.params["log_field"]),
                          "n": int(pos.nobs)},
        "tie_logit": {"log_field_coef": float(lg.params["log_field"]),
                      "log_field_OR": float(np.exp(lg.params["log_field"])),
                      "AD_coef": float(lg.params[AD])},
    }


def robustness(df_main, df_full, df_no26):
    print("\n=== 5. ROBUSTNESS ===")
    R["robust"] = {}
    main_ids = set(df_main["event_id"])

    # (a) clean vs full: re-fit linear models on full corpus
    R["robust"]["clean_vs_full"] = {}
    for out in CO_PRIMARY:
        rc, _ = linear_coef_table(df_main, out)
        rf, _ = linear_coef_table(df_full, out)
        R["robust"]["clean_vs_full"][out] = {
            "clean": {k: float(rc.params[k]) for k in ["log_field", "year_c"]},
            "full": {k: float(rf.params[k]) for k in ["log_field", "year_c"]},
            "n_clean": int(rc.nobs), "n_full": int(rf.nobs)}

    # (b) exclude-2026
    R["robust"]["exclude_2026"] = {}
    for out in CO_PRIMARY:
        ra, _ = linear_coef_table(df_main, out)
        rb, _ = linear_coef_table(df_no26, out)
        R["robust"]["exclude_2026"][out] = {
            "with_2026": {k: float(ra.params[k]) for k in ["log_field", "year_c"]},
            "no_2026": {k: float(rb.params[k]) for k in ["log_field", "year_c"]}}
        # Oaxaca uses LATE=2021-2025 already => unaffected; reported for completeness

    # (c) leave-top-team-out
    print("  leave-top-team-out (re-reading scores) ...")
    R["robust"]["leave_top_out"] = leave_top_team_out(main_ids)

    # (d) field-size stratified trend
    R["robust"]["field_stratified_trend"] = field_stratified_trend(df_main)

    # (e) gini with/without zero-score teams
    print("  gini excluding zero-score teams ...")
    R["robust"]["gini_zeroscore"] = gini_excluding_zeroscore(main_ids)

    # (f) zero-weight handling: re-fit dropping the zero-weight (unrated) events
    R["robust"]["drop_zeroweight"] = {}
    dz = df_main[df_main["zero_weight"] == 0]
    for out in CO_PRIMARY:
        r0, _ = linear_coef_table(dz, out)
        R["robust"]["drop_zeroweight"][out] = {
            "log_field": float(r0.params["log_field"]), "year_c": float(r0.params["year_c"]),
            "n": int(r0.nobs)}

    # (g) Deltas-style finite-N Gini normalization (guards the field-size result)
    R["robust"]["finite_n_gini"] = finite_n_gini(df_main)
    fn = R["robust"]["finite_n_gini"]
    print(f"  finite-N Gini: log_field {fn['log_field_raw']:+.4f} -> {fn['log_field_fn']:+.4f} "
          f"({fn['retained_pct']:.0f}% retained); AD gap {fn['ad_gap_raw']:+.4f} -> {fn['ad_gap_fn']:+.4f}")

    # (g2) winner_margin tie-at-top point mass: positive-only refit + tie model
    R["robust"]["winner_tie"] = winner_tie_robustness(df_main)
    wt = R["robust"]["winner_tie"]
    print(f"  winner ties: rate={wt['tie_rate_overall']:.3f}; AD coef {wt['full']['AD']:+.4f} (full) "
          f"-> {wt['positive_only']['AD']:+.4f} (positive-only); log_field "
          f"{wt['full']['log_field']:+.4f} -> {wt['positive_only']['log_field']:+.4f}; "
          f"tie~log_field OR={wt['tie_logit']['log_field_OR']:.2f}")

    # (h) tail diagnostics: is the Gini tail-driven? (re-reads scores)
    print("  tail diagnostics ...")
    R["robust"]["tail_diagnostics"] = tail_diagnostics(main_ids, df_main)
    td = R["robust"]["tail_diagnostics"]
    print(f"  tail: corr(gini,below10%)={td['corr_gini_below10']:+.2f}, "
          f"corr(gini,bottom50share)={td['corr_gini_bottom50']:+.2f}, "
          f"below10 ~ log_field slope={td['below10_logfield_slope']:+.4f} (z={td['below10_logfield_z']:.1f})")
    print("  done.")


# --------------------------------------------------------------- 5b. review addenda
def _comp_share_excl_format(df, outcome, early=EARLY, late=LATE):
    """Oaxaca composition share with format EXCLUDED from covariates (isolates field-size,
    rules out the 'composition share is just an AD-mix artifact' objection)."""
    d = df.dropna(subset=[outcome, "log_field", "log_weight", "onsite"]).copy()
    Xc = ["log_field", "log_weight", "onsite"]
    sE = d[d.year.between(*early)]
    sL = d[d.year.between(*late)]
    XE = np.column_stack([np.ones(len(sE)), sE[Xc].to_numpy(float)])
    XL = np.column_stack([np.ones(len(sL)), sL[Xc].to_numpy(float)])
    yE, yL = sE[outcome].to_numpy(float), sL[outcome].to_numpy(float)
    bE = np.linalg.lstsq(XE, yE, rcond=None)[0]
    endow = float((XL.mean(0) - XE.mean(0)) @ bE)
    dmean = yL.mean() - yE.mean()
    return float(endow / dmean) if abs(dmean) > 0.25 * abs(endow) else None


def revision_addenda(df):
    """Computes the exact numbers and probes requested by the adversarial review."""
    print("\n=== 5b. REVISION ADDENDA (review fixes) ===")
    A = {}
    # (1) corrected descriptives on the MAIN sample (n=1901)
    fs = df["n_teams"]
    A["field_median"] = float(fs.median())
    A["field_iqr"] = [float(fs.quantile(.25)), float(fs.quantile(.75))]
    A["field_range"] = [int(fs.min()), int(fs.max())]
    A["format_counts_main"] = {k: int(v) for k, v in df["format"].value_counts().items()}
    # format x field-size support (identification evidence: formats occupy different field ranges)
    _fb = pd.cut(df["n_teams"], [9, 50, 200, 10**7], labels=["10-50", "51-200", "200+"])
    _sup = df.assign(fb=_fb).groupby(["format", "fb"], observed=True).size().unstack(fill_value=0)
    A["format_field_support"] = {f: {b: int(_sup.loc[f, b]) for b in _sup.columns}
                                 for f in _sup.index}
    A["n_main"] = int(len(df))
    A["zeroweight_n_main"] = int((df["zero_weight"] == 1).sum())
    A["zeroweight_share_main"] = float((df["zero_weight"] == 1).mean())
    ratio = (df["parsed_rows"] / df["api_participants"]).replace([np.inf, -np.inf], np.nan).dropna()
    A["parsed_api_ratio_median"] = float(ratio.median())
    A["parsed_api_ratio_mean"] = float(ratio.mean())
    A["parsed_gt_api_share"] = float((df["parsed_rows"] > df["api_participants"]).mean())
    print(f"  field: median={A['field_median']:.0f} IQR={A['field_iqr']} range={A['field_range']}")
    print(f"  format(main {A['n_main']}): {A['format_counts_main']}")
    print(f"  zero-weight(main): n={A['zeroweight_n_main']} ({100*A['zeroweight_share_main']:.1f}%)")
    print(f"  parsed/api median ratio={A['parsed_api_ratio_median']:.2f} (mean {A['parsed_api_ratio_mean']:.2f}), "
          f"parsed>api share={A['parsed_gt_api_share']:.3f}")

    # (2) bootstrap 95% CI for Spearman rho(winner_margin, score_gini)
    sub = df[CO_PRIMARY].dropna().to_numpy(float)
    rng = np.random.default_rng(SEED)
    rhos = []
    for _ in range(BOOT):
        idx = rng.integers(0, len(sub), len(sub))
        rhos.append(stats.spearmanr(sub[idx, 0], sub[idx, 1]).statistic)
    A["rho_ci"] = [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))]
    print(f"  rho(wm,gini)={R['rho_winnermargin_gini']:+.4f}  bootstrap95%CI={A['rho_ci']}")

    # (3) format gap: raw vs conditioned on field size (how much of the gap is composition)
    A["format_gap"] = {}
    for out in CO_PRIMARY:
        raw = float(df[df.format == "Attack-Defense"][out].mean() - df[df.format == "Jeopardy"][out].mean())
        res, _ = linear_coef_table(df, out)
        adj = float(res.params["C(format, Treatment('Jeopardy'))[T.Attack-Defense]"])
        adj_p = float(res.pvalues["C(format, Treatment('Jeopardy'))[T.Attack-Defense]"])
        A["format_gap"][out] = {"raw_AD_minus_Jeopardy": raw, "adjusted_coef": adj,
                                "adjusted_p": adj_p,
                                "share_surviving_conditioning": float(adj / raw) if raw else None}
        print(f"  {out}: raw AD-Jeop gap={raw:+.4f}, adj coef={adj:+.4f} (p={adj_p:.3f}), "
              f"survives={100*adj/raw:.0f}%")

    # (4) twofold-pooled composition share alongside threefold (for the abstract range)
    A["composition_shares_gini"] = {
        "threefold_endow": R["oaxaca"]["score_gini"]["composition_share"],
        "twofold_pooled": (R["oaxaca"]["score_gini"]["composition_pooled"]
                           / R["oaxaca"]["score_gini"]["delta"]),
        "field_only": R["oaxaca"]["score_gini"]["endow_field_share"],
        "dfl": R["dfl"]["score_gini"]["composition_share_dfl"],
        "field_excluded": _comp_share_excl_format(df, "score_gini"),
    }
    print(f"  gini composition shares: {[round(v,3) if v else v for v in A['composition_shares_gini'].values()]}")

    # (5) Oaxaca window sensitivity + n-by-format per window
    A["window_sensitivity"] = {}
    for (e, l) in [((2011, 2015), (2021, 2025)), ((2011, 2013), (2023, 2025)),
                   ((2011, 2016), (2019, 2024)), ((2014, 2017), (2020, 2023))]:
        ob = oaxaca_blinder(df, "score_gini", early=e, late=l)
        A["window_sensitivity"][f"{e[0]}-{e[1]}_vs_{l[0]}-{l[1]}"] = {
            "delta": round(ob["delta"], 4),
            "composition_share": (round(ob["composition_share"], 3) if ob["composition_share"] else None),
            "field_only_share": (round(ob["endow_field_share"], 3) if ob["endow_field_share"] else None),
            "n_early": ob["n_early"], "n_late": ob["n_late"]}
    # n-by-format per main window
    for tag, (a, b) in [("early", EARLY), ("late", LATE)]:
        A.setdefault("window_format_n", {})[tag] = {
            k: int(v) for k, v in df[df.year.between(a, b)]["format"].value_counts().items()}
    print("  window sensitivity (gini composition share):",
          {k: v["composition_share"] for k, v in A["window_sensitivity"].items()})
    print("  window format n:", A["window_format_n"])

    # (6) within-JEOPARDY probe (homogeneous dynamic scoring): does field-size->Gini and the
    #     composition story survive WITHIN one format, ruling out a cross-format scoring artefact?
    jeop = df[df.format == "Jeopardy"].copy()
    A["within_jeopardy"] = {}
    for out in CO_PRIMARY:
        d = jeop.dropna(subset=[out, "log_field", "log_weight", "onsite"]).copy()
        rr = smf.ols(f"{out} ~ year_c + log_field + log_weight + onsite", data=d).fit(cov_type="HC1")
        A["within_jeopardy"][out] = {"log_field": float(rr.params["log_field"]),
                                     "log_field_z": float(rr.tvalues["log_field"]),
                                     "year_c": float(rr.params["year_c"]),
                                     "n": int(rr.nobs)}
    ob_j = oaxaca_blinder(jeop, "score_gini")
    A["within_jeopardy"]["gini_composition_share"] = (
        round(ob_j["composition_share"], 3) if ob_j["composition_share"] else None)
    A["within_jeopardy"]["gini_delta"] = round(ob_j["delta"], 4)
    print(f"  within-Jeopardy: gini log_field={A['within_jeopardy']['score_gini']['log_field']:+.4f} "
          f"(z={A['within_jeopardy']['score_gini']['log_field_z']:.1f}); "
          f"wm log_field={A['within_jeopardy']['winner_margin']['log_field']:+.4f}; "
          f"gini composition share={A['within_jeopardy']['gini_composition_share']}")

    # (7) standardized PCA of the six balance indicators (descriptive construct-structure check,
    #     NOT a formal dimensionality test: four indicators are deliberately redundant top-shares)
    pca_cols = ["winner_margin", "top1_share", "top5_share", "top10_share", "hhi", "score_gini"]
    Xp = df[pca_cols].dropna()
    Zp = (Xp - Xp.mean()) / Xp.std()
    sv = np.linalg.svd(Zp.to_numpy(float), full_matrices=False)[1]
    evr = sv ** 2 / (sv ** 2).sum()
    eig = sv ** 2 / (len(Xp) - 1)
    A["pca"] = {"n": int(len(Xp)), "measures": pca_cols,
                "explained_var_ratio": [round(float(x), 3) for x in evr],
                "eigenvalues": [round(float(x), 3) for x in eig],
                "n_eigenvalues_gt1": int((eig > 1).sum()),
                "var_first2": round(float(evr[:2].sum()), 3)}
    print(f"  PCA: eigenvalues={A['pca']['eigenvalues']} (>1: {A['pca']['n_eigenvalues_gt1']}), "
          f"first-2 var={A['pca']['var_first2']}")
    R["addenda"] = A


# ----------------------------------------------------------------------------- figures
# Colour figures using the colour-blind-safe Okabe-Ito palette, with REDUNDANT encoding
# (distinct markers + line styles, not colour alone) so they remain legible in greyscale /
# for colour-vision-deficient readers. No baked-in titles (the LaTeX \caption carries the text).
C_BLUE, C_ORANGE, C_GREEN, C_VERM, C_SKY, C_PURPLE = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7")
FMTS = ["Jeopardy", "Attack-Defense", "Hack quest"]
FMT_MARK = {"Jeopardy": "o", "Attack-Defense": "s", "Hack quest": "^"}
FMT_COLOR = {"Jeopardy": C_BLUE, "Attack-Defense": C_VERM, "Hack quest": C_GREEN}


def _conf_ellipse(x, y, ax, n_std=1.0, **kw):
    """Add an n_std DISPERSION ellipse (data spread, NOT a confidence region) for (x,y)."""
    import matplotlib.transforms as mtransforms
    from matplotlib.patches import Ellipse
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return
    cov = np.cov(x, y)
    pear = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    rx, ry = np.sqrt(1 + pear), np.sqrt(1 - pear)
    ell = Ellipse((0, 0), width=2 * rx, height=2 * ry, fill=False, **kw)
    sx, sy = np.sqrt(cov[0, 0]) * n_std, np.sqrt(cov[1, 1]) * n_std
    tr = (mtransforms.Affine2D().rotate_deg(45).scale(sx, sy)
          .translate(np.mean(x), np.mean(y)))
    ell.set_transform(tr + ax.transData)
    ax.add_patch(ell)


def _binned(x, y, q=8, boot=400, rng=None):
    """Quantile-bin x; per bin return (centre x, mean y, bootstrap 2.5%, 97.5%) of the bin mean.
    Bootstrap (not 1.96*SE) because winner_margin / below10_share are bounded and skewed."""
    rng = rng or np.random.default_rng(SEED)
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)}).dropna()
    if len(d) < 10 or d["x"].nunique() < q:
        q = max(2, min(q, d["x"].nunique() // 2 or 2))
    try:
        d["b"] = pd.qcut(d["x"], q, duplicates="drop")
    except ValueError:
        return (np.array([]),) * 4
    xc, ym, ylo, yhi = [], [], [], []
    for _, g in d.groupby("b", observed=True):
        v = g["y"].to_numpy(float)
        if len(v) < 5:
            continue
        bs = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(boot)])
        xc.append(float(g["x"].mean())); ym.append(float(v.mean()))
        ylo.append(float(np.percentile(bs, 2.5))); yhi.append(float(np.percentile(bs, 97.5)))
    return np.array(xc), np.array(ym), np.array(ylo), np.array(yhi)


def figures(df):
    print("\n=== 6. FIGURES ===")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
    rng = np.random.default_rng(SEED)
    d = df.dropna(subset=CO_PRIMARY).copy()

    from scipy.stats import gaussian_kde

    def _save(fig, stem):
        """PNG (300 dpi, review) + PDF (vector, production; scatters are rasterized=True)."""
        fig.savefig(os.path.join(FIGS, stem + ".png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(FIGS, stem + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    # ---- Fig 1: COMPETITIVE-BALANCE DESIGN SPACE (flagship; upgrades the balance plane) ----
    # Main: scatter (colour = log field) + grey density contours of the full cloud + format
    # centroids + field-size quartile trajectory. Marginals: per-format KDEs (Okabe-Ito).
    # Colour semantics: viridis = field size (points + colourbar); Okabe-Ito = format
    # (centroid markers + marginal curves). No ellipses (contours carry the spread).
    fig = plt.figure(figsize=(7.6, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[5, 1.15], height_ratios=[1.15, 5],
                          hspace=0.05, wspace=0.05)
    axM = fig.add_subplot(gs[1, 0])
    axX = fig.add_subplot(gs[0, 0], sharex=axM)
    axY = fig.add_subplot(gs[1, 1], sharey=axM)
    axC = fig.add_subplot(gs[0, 1]); axC.axis("off")
    gx, gy = d["score_gini"].to_numpy(), d["winner_margin"].to_numpy()
    sc = axM.scatter(gx, gy, s=7, c=d["log_field"], cmap="viridis", alpha=0.5,
                     edgecolors="none", rasterized=True, zorder=1)
    # density contours of the full event cloud
    kde = gaussian_kde(np.vstack([gx, gy]))
    xg = np.linspace(0, 1, 160); yg = np.linspace(0, max(0.78, gy.max() + 0.04), 160)
    XX, YY = np.meshgrid(xg, yg)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    lv = np.unique(np.percentile(ZZ[ZZ > 0], [70, 84, 93, 98]))
    axM.contour(XX, YY, ZZ, levels=lv, colors="0.35", linewidths=0.7, zorder=2)
    for f in FMTS:
        sub = d[d["format"] == f]
        if len(sub) == 0:
            continue
        axM.scatter([sub["score_gini"].mean()], [sub["winner_margin"].mean()],
                    marker=FMT_MARK[f], s=170, facecolor=FMT_COLOR[f], edgecolor="k",
                    lw=1.4, zorder=5, label=f"{f} (n={len(sub)})")
    # field-size quartile trajectory (means per quartile, small -> large fields)
    fq = R["by_fieldquartile"]; qs = ["Q1", "Q2", "Q3", "Q4"]
    qx = [fq[q]["score_gini"] for q in qs]; qy = [fq[q]["winner_margin"] for q in qs]
    qn = [int(round(fq[q]["n_teams"])) for q in qs]
    for i in range(3):
        axM.annotate("", xy=(qx[i + 1], qy[i + 1]), xytext=(qx[i], qy[i]), zorder=6,
                     arrowprops=dict(arrowstyle="-|>", color="k", lw=1.6, shrinkA=2, shrinkB=2))
    axM.plot(qx, qy, "o", color="k", ms=4, zorder=6)
    axM.annotate(f"smallest-field quartile\n({qn[0]} teams)", (qx[0], qy[0]),
                 textcoords="offset points", xytext=(-9, 4), ha="right",
                 fontsize=7.5, style="italic", zorder=6)
    axM.annotate(f"largest-field quartile\n({qn[3]} teams)", (qx[3], qy[3]),
                 textcoords="offset points", xytext=(10, -16), fontsize=7.5,
                 style="italic", zorder=6)
    axM.set_xlabel("score Gini  (whole-field inequality)")
    axM.set_ylabel("winner margin  (top concentration)")
    axM.set_xlim(0, 1); axM.set_ylim(-0.02, max(0.78, gy.max() + 0.04))
    axM.text(0.985, 0.975, f"Spearman $\\rho$ = {R['rho_winnermargin_gini']:+.3f}\n"
             f"95% CI [{R['addenda']['rho_ci'][0]:+.2f}, {R['addenda']['rho_ci'][1]:+.2f}]",
             transform=axM.transAxes, ha="right", va="top", fontsize=8,
             bbox=dict(boxstyle="round", fc="white", ec="0.6"))
    axM.legend(loc="upper left", fontsize=7.5, frameon=True, borderpad=0.4,
               handletextpad=0.3, title="format centroids", title_fontsize=7.5)
    # marginals: per-format KDEs
    for f in FMTS:
        sub = d[d["format"] == f]
        if len(sub) < 10:
            continue
        kx = gaussian_kde(sub["score_gini"])
        axX.plot(xg, kx(xg), color=FMT_COLOR[f], lw=1.4)
        ky = gaussian_kde(sub["winner_margin"])
        axY.plot(ky(yg), yg, color=FMT_COLOR[f], lw=1.4)
    for a in (axX, axY):
        a.grid(False)
    # NOTE: axX shares x with the main axes and axY shares y — clearing the SHARED locator
    # would blank the main plot's ticks too. Clear only each marginal's own (unshared) axis.
    axX.set_yticks([]); axY.set_xticks([])
    axX.tick_params(labelbottom=False)
    axY.tick_params(labelleft=False)
    axX.set_ylabel("density", fontsize=7); axY.set_xlabel("density", fontsize=7)
    cb = fig.colorbar(sc, ax=axC, fraction=0.9, pad=0.02, orientation="horizontal")
    cb.set_label("field size (log)", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    _save(fig, "F1_design_space")

    # ---- Fig 2: SCOREBOARD ANATOMY (new) — four archetypal events from the RAW placements.
    # Deterministic selection (no cherry-picking): within each pool, the event whose
    # (Gini, margin[, log field]) is nearest (z-scored Euclidean) to the pool medians.
    raw_path = os.path.join(ROOT, "data", "processed", "paper_a", "event_scores_enriched.csv")
    em_path = os.path.join(ROOT, "data", "processed", "paper_a", "events_master.csv")
    if os.path.exists(raw_path):
        raw = pd.read_csv(raw_path, usecols=["event_id", "score"])
        titles = pd.read_csv(em_path, usecols=["event_id", "title", "year"]) if os.path.exists(em_path) else None
        tail_all = pd.read_csv(os.path.join(DERIVED, "tail_per_event.csv"))
        pool = d.merge(tail_all[["event_id", "below10_share"]], on="event_id", how="left")

        def _nearest(p, cols):
            z = (p[cols] - p[cols].median()) / p[cols].std().replace(0, 1)
            return p.loc[(z ** 2).sum(axis=1).idxmin()]

        archetypes = []
        p1 = pool[(pool["format"] == "Attack-Defense") & (pool["n_teams"] <= 60)]
        if len(p1):
            archetypes.append(("(a) small Attack-Defense", _nearest(p1, ["score_gini", "winner_margin"])))
        p2 = pool[(pool["format"] == "Jeopardy") & (pool["n_teams"] >= 500)]
        if len(p2):
            archetypes.append(("(b) large Jeopardy", _nearest(p2, ["score_gini", "winner_margin"])))
        p3 = pool
        archetypes.append(("(c) typical event", _nearest(p3, ["score_gini", "winner_margin", "log_field"])))
        p4 = pool[pool["winner_margin"] == 0]
        if len(p4):
            archetypes.append(("(d) top-two tie", _nearest(p4, ["score_gini", "log_field"])))

        fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), sharex=True, sharey=True)
        for ax, (tag, ev) in zip(axes.ravel(), archetypes):
            sc_ev = raw.loc[raw["event_id"] == ev["event_id"], "score"].sort_values(ascending=False).to_numpy(float)
            if len(sc_ev) == 0 or sc_ev[0] <= 0:
                ax.set_axis_off(); continue
            n = len(sc_ev); s1 = sc_ev[0]
            xr = np.arange(n) / max(n - 1, 1); yr_ = sc_ev / s1
            col = FMT_COLOR.get(ev["format"], "0.3")
            ax.plot(xr, yr_, color=col, lw=1.7, zorder=3)
            ax.axhline(0.10, color="0.45", lw=0.8, ls="--", zorder=2)
            below = yr_ < 0.10
            if below.any():
                x0 = xr[np.argmax(below)]
                ax.axvspan(x0, 1.0, color="0.5", alpha=0.12, zorder=1)
            ax.plot(xr[:2], yr_[:2], "o", color="k", ms=5, zorder=4)   # the top-two teams
            ttl = ""
            if titles is not None:
                trow = titles[titles["event_id"] == ev["event_id"]]
                if len(trow):
                    t_full = str(trow.iloc[0]["title"]); ttl = t_full[:25] + ("\u2026" if len(t_full) > 25 else "")
            ax.text(0.98, 0.96,
                    f"{ttl} ({int(ev['year'])})\n{ev['format']}, n = {int(ev['n_teams'])}\n"
                    f"margin = {ev['winner_margin']:.2f}   Gini = {ev['score_gini']:.2f}\n"
                    f"{(yr_ < 0.10).mean():.0%} of teams < 10% of winner",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                    bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
            ax.text(0.02, 0.05, tag, transform=ax.transAxes, fontsize=9, va="bottom")
            ax.set_ylim(-0.04, 1.04); ax.set_xlim(-0.01, 1.01)
        for ax in axes[1]:
            ax.set_xlabel("rank percentile  (0 = winner, 1 = last place)", fontsize=9)
        for ax in axes[:, 0]:
            ax.set_ylabel("score / winner score", fontsize=9)
        fig.tight_layout()
        _save(fig, "F2_anatomy")
    else:
        print("  !! raw placements not found — skipping F2_anatomy")

    # ---- Fig 3: REVERSE SCISSORS; 3 panels share x = field size (log scale, real team counts) ----
    tail_path = os.path.join(DERIVED, "tail_per_event.csv")
    if not os.path.exists(tail_path):
        raise FileNotFoundError(f"{tail_path} missing — run robustness() (tail_diagnostics) before figures().")
    tail = pd.read_csv(tail_path)
    dd = d.merge(tail[["event_id", "below10_share"]], on="event_id", how="left")
    jeo = dd[dd["format"] == "Jeopardy"]
    panels = [("winner_margin", "winner margin", "(a) winner margin falls"),
              ("score_gini", "score Gini", "(b) score Gini rises"),
              ("below10_share", "share of teams < 10% of winner", "(c) low-scoring tail lengthens")]
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 8.0), sharex=True)
    for ax, (col, ylab, tag) in zip(axes, panels):
        xa, ya, ylo, yhi = _binned(dd["log_field"], dd[col], q=9, rng=rng)
        ax.fill_between(xa, ylo, yhi, color=C_BLUE, alpha=0.18, zorder=1)
        ax.plot(xa, ya, "-o", color=C_BLUE, ms=3.5, lw=1.6, zorder=3, label="all events (marginal)")
        xj, yj, _, _ = _binned(jeo["log_field"], jeo[col], q=7, rng=rng)
        ax.plot(xj, yj, "--s", color=C_ORANGE, ms=3, lw=1.4, zorder=2, label="Jeopardy only (within-format)")
        ax.set_ylabel(ylab, fontsize=9)
        ax.text(0.02, 0.92, tag, transform=ax.transAxes, fontsize=9, va="top")
        if col == "winner_margin":
            ax.legend(fontsize=8, frameon=False, loc="upper right")
    tickn = [20, 50, 100, 250, 500, 1000]
    axes[-1].set_xticks(np.log(tickn)); axes[-1].set_xticklabels([str(t) for t in tickn])
    axes[-1].set_xlabel("field size (teams, log scale)")
    fig.tight_layout()
    _save(fig, "F3_scissors")

    # ---- Fig 4: TREND AS COMPOSITION — (a) yearly Gini DISTRIBUTION ridgeline with the raw
    #      and covariate-adjusted mean trajectories overlaid; (b) Oaxaca waterfall in levels;
    #      (c) composition share across specifications + window range.
    obj = R["oaxaca"]["score_gini"]; A = R["addenda"]
    fig = plt.figure(figsize=(11.4, 7.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], hspace=0.42, wspace=0.28)
    # Panel (a): ridgeline of per-event Gini by year (mass shift = composition made visible)
    axRg = fig.add_subplot(gs[:, 0])
    yrs_all = sorted(int(y) for y in d["year"].unique())
    med_field = d.groupby("year")["n_teams"].median()
    vnorm = plt.Normalize(np.log(med_field.min()), np.log(med_field.max()))
    cmap = plt.get_cmap("viridis")
    xgrid = np.linspace(0.10, 1.0, 240)
    step = 1.0
    yd = {int(k): v for k, v in R["yearly"]["score_gini"].items()}
    gc = R["gam_curve"]["score_gini"]
    means_xy, adj_xy = [], []
    for i, y in enumerate(yrs_all):
        g = d.loc[d["year"] == y, "score_gini"].dropna().to_numpy(float)
        base = i * step
        if len(g) >= 8:
            dens = gaussian_kde(g)(xgrid)
        else:  # sparse early years: smoothed histogram
            hist, edges = np.histogram(g, bins=8, range=(0.10, 1.0), density=True)
            dens = np.interp(xgrid, (edges[:-1] + edges[1:]) / 2, hist)
        h = dens / dens.max() * 0.88 * step if dens.max() > 0 else dens
        axRg.fill_between(xgrid, base, base + h, color=cmap(vnorm(np.log(med_field[y]))),
                          alpha=0.85, lw=0.6, edgecolor="white", zorder=2 + i)
        m = yd[y]["mean"]
        means_xy.append((m, base))
        af = np.interp(y, gc["year"], gc["fit"])
        adj_xy.append((af, base))
    axRg.plot(*zip(*means_xy), "-o", color="k", ms=3.5, lw=1.2, zorder=60, label="raw yearly mean")
    axRg.plot(*zip(*adj_xy), "--", color=C_VERM, lw=1.8, zorder=60,
              label="covariate-adjusted mean")
    axRg.set_yticks([i * step for i in range(len(yrs_all))])
    axRg.set_yticklabels([f"{y}*" if y == 2026 else str(y) for y in yrs_all], fontsize=8)
    axRg.set_xlabel("score Gini (per-event distribution by year; *2026 partial)", fontsize=9)
    axRg.set_xlim(0.10, 1.0); axRg.grid(False)
    axRg.legend(fontsize=7.5, frameon=True, loc="upper left")
    axRg.text(0.02, 1.02, "(a) the Gini mass shifts right as large-field events proliferate",
              transform=axRg.transAxes, fontsize=9, va="bottom")
    sm_ = plt.cm.ScalarMappable(cmap=cmap, norm=vnorm); sm_.set_array([])
    cax = axRg.inset_axes([0.66, 0.075, 0.30, 0.016])
    cbr = fig.colorbar(sm_, cax=cax, orientation="horizontal")
    cbr.set_label("median field size (log)", fontsize=7); cbr.ax.tick_params(labelsize=6.5)
    # Panel (b): Oaxaca waterfall in levels
    axA = fig.add_subplot(gs[0, 1])
    e_mask = d["year"].between(EARLY[0], EARLY[1]); l_mask = d["year"].between(LATE[0], LATE[1])
    m_early = float(d.loc[e_mask, "score_gini"].mean()); m_late = float(d.loc[l_mask, "score_gini"].mean())
    comps = [("early mean\n2011\u20132015", m_early, "0.55"),
             ("composition", obj["endowments"], C_ORANGE),
             ("structure", obj["coefficients"], C_SKY),
             ("interaction", obj["interaction"], C_GREEN),
             ("late mean\n2021\u20132025", m_late, "0.55")]
    run = 0.0
    for i, (lab, v, col) in enumerate(comps):
        if i == 0 or i == len(comps) - 1:
            axA.bar(i, v, 0.62, color=col, edgecolor="k", lw=0.6, zorder=3)
            run = v if i == 0 else run
            axA.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.5)
        else:
            b0 = run; run = run + v
            axA.bar(i, v, 0.62, bottom=b0, color=col, edgecolor="k", lw=0.6, zorder=3)
            axA.text(i, max(b0, run) + 0.004, f"{v:+.3f}", ha="center", fontsize=7.5)
        if i < len(comps) - 1:
            axA.plot([i + 0.31, i + 1 - 0.31], [run, run], color="0.4", lw=0.8, ls=":", zorder=2)
    axA.set_xticks(range(len(comps))); axA.set_xticklabels([c[0] for c in comps], fontsize=7.5)
    axA.set_ylim(m_early - 0.03, max(run, m_late, m_early + obj["endowments"]) + 0.025)
    axA.set_ylabel("mean score Gini", fontsize=8.5)
    axA.text(0.02, 1.05, "(b) decomposition of the rise (waterfall)", transform=axA.transAxes, fontsize=9)
    # Panel (c): composition share across specifications + window range
    axB = fig.add_subplot(gs[1, 1])
    cs = A["composition_shares_gini"]
    items = [("threefold", cs["threefold_endow"]), ("twofold pooled", cs["twofold_pooled"]),
             ("DFL reweight", cs["dfl"]), ("format-excluded", cs["field_excluded"]),
             ("within-Jeopardy", A["within_jeopardy"]["gini_composition_share"])]
    items = [(k, v) for k, v in items if v is not None]
    wshares = [v["composition_share"] for v in A["window_sensitivity"].values() if v["composition_share"] is not None]
    yB = np.arange(len(items) + 1)
    for i, (k, v) in enumerate(items):
        axB.plot(100 * v, i, "o", color=C_BLUE, ms=8, zorder=3)
    axB.plot([100 * min(wshares), 100 * max(wshares)], [len(items), len(items)], "-", color=C_VERM, lw=2.5, zorder=3)
    axB.plot(100 * np.mean(wshares), len(items), "|", color=C_VERM, ms=14, mew=2, zorder=4)
    axB.axvline(100, color="0.3", lw=0.9, ls="-")
    axB.axvline(50, color="0.6", lw=0.8, ls=":")
    axB.set_yticks(yB)
    axB.set_yticklabels([k for k, _ in items] + ["window range\n(4 windows)"], fontsize=8.5)
    axB.set_xlabel("composition share of the Gini change (%)", fontsize=8.5)
    axB.set_xlim(0, max(130, 1.1 * 100 * max(max(wshares), max(v for _, v in items))))
    axB.text(0.02, 1.05, "(c) composition share is robust across specifications", transform=axB.transAxes, fontsize=9)
    axB.text(101, -0.4, "100%", fontsize=7, color="0.3")
    _save(fig, "F4_trend_decomp")

    # ---- Fig S1 (appendix): format x field-size support heatmap ----
    dd2 = df.copy()
    dd2["fb"] = pd.cut(dd2["n_teams"], [9, 50, 200, 10**7], labels=["10–50", "51–200", "200+"])
    sup = dd2.pivot_table(index="format", columns="fb", values="event_id", aggfunc="count", observed=True)
    sup = sup.reindex(FMTS)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    im = ax.imshow(sup.fillna(0).values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(sup.shape[1])); ax.set_xticklabels(sup.columns)
    ax.set_yticks(range(sup.shape[0])); ax.set_yticklabels(sup.index)
    vmax = np.nanmax(sup.values)
    for i in range(sup.shape[0]):
        for j in range(sup.shape[1]):
            v = sup.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{int(v)}", ha="center", va="center",
                        color="white" if v < 0.55 * vmax else "black", fontsize=10)
    ax.set_xlabel("field size (teams)"); ax.set_ylabel("format")
    ax.grid(False)
    fig.tight_layout()
    _save(fig, "A1_support")

    # ---- Fig A2 (appendix): measure correlation matrix (convergent/discriminant validity) ----
    # Lower triangle only (upper is redundant), readable labels, no self-correlation diagonal.
    order = ["winner_margin", "top1_share", "top5_share", "top10_share", "hhi", "score_gini"]
    labels = ["winner margin", "top-1 share", "top-5 share", "top-10 share", "HHI", "score Gini"]
    sm = pd.DataFrame(R["spearman_matrix"]).reindex(index=order, columns=order).astype(float).values
    mask = np.triu(np.ones_like(sm, dtype=bool))          # hide diagonal + upper triangle
    smm = np.ma.masked_array(sm, mask=mask)
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    cmap_cw = plt.get_cmap("coolwarm").copy(); cmap_cw.set_bad("white")
    im = ax.imshow(smm, cmap=cmap_cw, vmin=-1, vmax=1)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(order)):
        for j in range(len(order)):
            if mask[i, j]:
                continue
            v = sm[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.6 else "black", fontsize=7.5)
    cb = fig.colorbar(im, fraction=0.046, pad=0.04); cb.set_label("Spearman $\\rho$")
    ax.grid(False)
    fig.tight_layout()
    _save(fig, "A2_corr")

    print("  wrote F1_design_space, F2_anatomy, F3_scissors, F4_trend_decomp, A1_support, A2_corr to", FIGS)


# ----------------------------------------------------------------------------- tables
def write_tables(df_main, df_full):
    print("\n=== 7. TABLES ===")
    # T1: sample & gating + year/format/field distribution
    full = load("full")
    rows_year = (df_main.groupby("year").size().rename("clean_events"))
    t1 = pd.DataFrame({
        "clean_events": rows_year,
        "median_field": df_main.groupby("year")["n_teams"].median().round(0),
    }).reset_index()
    t1.to_csv(os.path.join(TABLES, "T1_sample_by_year.csv"), index=False)

    fmt_counts = df_main["format"].value_counts()
    sup = R.get("addenda", {}).get("format_field_support", {})
    def _suprow(ff):
        s = sup.get(ff, {})
        return " / ".join(str(s.get(b, 0)) for b in ["10-50", "51-200", "200+"])
    with open(os.path.join(TABLES, "T1_sample.md"), "w") as f:
        f.write("# T1. Sample and gating\n\n")
        # mirrors the PDF Table 1 (md_to_sn.py); the gating ladder, single-sourced counts.
        f.write("- Scored events on disk: 2,090\n")
        f.write("- Clean events (parser_status=='ok'): 1,945\n")
        f.write(f"- Main sample (clean, >= {MIN_N} teams): {len(df_main):,}\n")
        f.write("- Full-covariate model sample: 1,897\n")
        f.write(f"- Format (clean): " + ", ".join(f"{k} {v}" for k, v in fmt_counts.items())
                + f" (sum {int(fmt_counts.sum())}; one main-sample event carries no format label)\n")
        f.write(f"- Field size (clean): median {df_main.n_teams.median():.0f}, "
                f"IQR [{df_main.n_teams.quantile(.25):.0f}, {df_main.n_teams.quantile(.75):.0f}], "
                f"range [{df_main.n_teams.min():.0f}, {df_main.n_teams.max():.0f}]\n")
        f.write("- Support, format x field size (10-50 / 51-200 / 200+, known-format events): "
                f"Jeopardy {_suprow('Jeopardy')}; Attack-Defense {_suprow('Attack-Defense')}; "
                f"Hack-quest {_suprow('Hack quest')}\n\n")
        f.write(t1.to_markdown(index=False))

    # T2: trend coefficient table (linear year, HC1) for both co-primary + 2 secondary
    def coef_md(outs):
        tbl = {}
        for out in outs:
            res, _ = linear_coef_table(df_main, out)
            tbl[out] = {k: f"{res.params[k]:+.4f} ({res.bse[k]:.4f})" for k in res.params.index}
            tbl[out]["R2"] = f"{res.rsquared:.3f}"
            tbl[out]["N"] = f"{int(res.nobs)}"
        return pd.DataFrame(tbl)
    T2 = coef_md(CO_PRIMARY + ["top1_share", "eff_competitors"])
    T2.to_csv(os.path.join(TABLES, "T2_trend_models.csv"))
    with open(os.path.join(TABLES, "T2_trend_models.md"), "w") as f:
        f.write("# T2. Event-level models (HC1 robust SE; coef (SE))\n\n")
        f.write("year_c = year centered; log_field = log teams; base format = Jeopardy.\n\n")
        f.write(T2.to_markdown())

    # T3: Oaxaca + DFL
    with open(os.path.join(TABLES, "T3_decomposition.md"), "w") as f:
        f.write(f"# T3. Decomposition of the {EARLY}->{LATE} change\n\n")
        for out in CO_PRIMARY:
            ob = R["oaxaca"][out]
            dfl = R["dfl"][out]
            f.write(f"## {out}\n")
            f.write(f"- mean {EARLY} = {ob['mean_early']:.4f} (n={ob['n_early']}); "
                    f"mean {LATE} = {ob['mean_late']:.4f} (n={ob['n_late']}); "
                    f"Delta = {ob['delta']:+.4f}\n")
            if ob["net_negligible"]:
                f.write(f"- NET CHANGE NEGLIGIBLE; report levels (offsetting forces): "
                        f"composition(endow) {ob['endowments']:+.4f}, "
                        f"structure(coef) {ob['coefficients']:+.4f}, interaction {ob['interaction']:+.4f}\n")
                f.write(f"- Field-size composition pressure (would lower it): "
                        f"{ob['endow_field_only']:+.4f}\n\n")
            else:
                f.write(f"- Threefold: composition(endow) {ob['endowments']:+.4f} "
                        f"({100*ob['composition_share']:.0f}%), "
                        f"structure(coef) {ob['coefficients']:+.4f}, interaction {ob['interaction']:+.4f}\n")
                f.write(f"- Field-size-only composition: {ob['endow_field_only']:+.4f} "
                        f"({100*ob['endow_field_share']:.0f}% of Delta)\n")
                f.write(f"- DFL reweight composition share: {100*dfl['composition_share_dfl']:.0f}%\n\n")
        # addenda: twofold/field-excluded/window-sensitivity/within-Jeopardy
        A = R.get("addenda", {})
        if A:
            cs = A["composition_shares_gini"]
            f.write("## score_gini composition shares (variants)\n")
            f.write(f"- threefold endowments: {100*cs['threefold_endow']:.0f}% | "
                    f"twofold pooled: {100*cs['twofold_pooled']:.0f}% | "
                    f"field-only: {100*cs['field_only']:.0f}% | "
                    f"DFL: {100*cs['dfl']:.0f}% | "
                    f"format-excluded: {100*cs['field_excluded']:.0f}%\n\n")
            f.write("## window sensitivity (score_gini composition share)\n\n")
            f.write("| window | Delta | composition share | field-only | n_early | n_late |\n")
            f.write("|---|---|---|---|---|---|\n")
            for k, v in A["window_sensitivity"].items():
                cs2 = f"{100*v['composition_share']:.0f}%" if v["composition_share"] else "n/a"
                fo = f"{100*v['field_only_share']:.0f}%" if v["field_only_share"] else "n/a"
                f.write(f"| {k} | {v['delta']:+.4f} | {cs2} | {fo} | {v['n_early']} | {v['n_late']} |\n")
            f.write(f"\n- Window format counts: early {A['window_format_n']['early']}, "
                    f"late {A['window_format_n']['late']}\n")
            wj = A["within_jeopardy"]
            f.write(f"- Within-Jeopardy (within-format, removes cross-format scoring heterogeneity): gini log_field "
                    f"{wj['score_gini']['log_field']:+.4f} (z={wj['score_gini']['log_field_z']:.1f}), "
                    f"gini composition share {100*wj['gini_composition_share']:.0f}%\n")
            f.write("\n## format gap: raw vs conditioned on field size\n")
            for out, g in A["format_gap"].items():
                surv = f"{100*g['share_surviving_conditioning']:.0f}%" if g["share_surviving_conditioning"] else "n/a"
                f.write(f"- {out}: raw AD-Jeopardy gap {g['raw_AD_minus_Jeopardy']:+.4f}, "
                        f"adjusted coef {g['adjusted_coef']:+.4f} (p={g['adjusted_p']:.3f}), "
                        f"{surv} survives conditioning\n")
    print("  wrote T1-T3 to", TABLES)


# ----------------------------------------------------------------------------- main
def main():
    df_main = load("main")
    df_full = load("full")
    df_no26 = load("main_no2026")
    R["meta"] = {"min_n": MIN_N, "boot": BOOT, "seed": SEED,
                 "n_main": int(len(df_main)), "n_full": int(len(df_full)),
                 "n_main_no2026": int(len(df_no26)),
                 "early": EARLY, "late": LATE,
                 "co_primary": CO_PRIMARY, "secondary": SECONDARY}
    print(f"main sample n={len(df_main)}, full n={len(df_full)}, no-2026 n={len(df_no26)}")

    multidimensionality(df_main)
    descriptive(df_main)
    trend_models(df_main)
    decomposition(df_main)
    robustness(df_main, df_full, df_no26)
    revision_addenda(df_main)
    figures(df_main)
    write_tables(df_main, df_full)

    with open(os.path.join(DERIVED, "results_s1.json"), "w") as f:
        json.dump(R, f, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else o)
    print("\nwrote", os.path.join(DERIVED, "results_s1.json"))


if __name__ == "__main__":
    main()
