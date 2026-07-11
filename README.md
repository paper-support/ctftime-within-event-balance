# Within-Event Competitive Balance in CTF (replication package)

Replication code and derived data for the paper:

> **Two Faces of Competitive Balance in Capture-the-Flag Esports: Top Concentration versus Distributional Spread**
> (Author information withheld for double-anonymized peer review.)
> Manuscript under review.

We measure **within-event competitive balance** across 2,090 scored CTFtime events using two
co-primary measures — a scale-invariant top-concentration measure (`winner_margin`) and the
whole-distribution `score_gini` — and decompose the aggregate Gini trend into composition vs.
within-stratum change.

## What is in this repository

```
code/
  build_s1.py            # builds the per-event balance table from raw scoreboards
  analyze_s1_full.py     # main analysis: trend models (HC1), Oaxaca/DFL decomposition,
                         #   robustness suite, and all figures + tables
  diagnose_s1.py         # data-quality diagnostics
  make_repro_manifest.py # writes the SHA-256 provenance manifest
  derived/
    event_balance.csv      # PRIMARY released artifact: one row per event, both balance
                           #   measures + covariates (year, format, weight, onsite, field size)
    results_s1.json        # every number reported in the paper (single source of truth)
    tail_per_event.csv     # low-scoring-tail diagnostics (derived)
    REPRODUCIBILITY.md     # SHA-256 manifest of the input tables + environment notes
    figs/                  # main figures F1–F4 + appendix figures A1–A2 (PNG, 300 dpi)
    tables/                # supporting tables (Markdown + CSV)
data/
  events_master.csv        # event-level metadata (input table)
```

`results_s1.json` and `event_balance.csv` together contain **every quantity reported in the
paper**; `analyze_s1_full.py` is the exact code that produced them.

## Reproducing the analysis

Requirements (Python ≥ 3.10):

```
pip install pandas numpy scipy statsmodels matplotlib
```

The verifiable outputs (`event_balance.csv`, `results_s1.json`, `tail_per_event.csv`, the figures
and tables) are provided directly, so all reported numbers can be checked without re-downloading
the raw data. `analyze_s1_full.py` documents, line by line, how each quantity is computed. One
figure, the scoreboard-anatomy panel, draws individual team scores for a few example events and
therefore needs the raw scoreboards to regenerate; every reported number and all other figures
reproduce from the provided derived tables.

## Raw data / provenance

The **raw per-team scoreboards** are public and were collected from **CTFtime**
(<https://ctftime.org>). They are large and are *not* redistributed here; the derived
`event_balance.csv` is provided instead, and `code/derived/REPRODUCIBILITY.md` records the
SHA-256 hashes and collection snapshot date that fix provenance. Building `event_balance.csv`
from scratch (via `build_s1.py`) requires those public raw scoreboards.

## Citation

```bibtex
@unpublished{twofaces2026,
  author  = {{Author names withheld for double-anonymized review}},
  title   = {Two Faces of Competitive Balance in Capture-the-Flag Esports:
             Top Concentration versus Distributional Spread},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## License

Code is released under the MIT License (see `LICENSE`). The derived data are made available for
research reuse with attribution; the underlying raw scoreboards are the property of CTFtime and
its organizers.
