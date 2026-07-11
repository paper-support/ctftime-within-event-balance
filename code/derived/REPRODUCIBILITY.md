# Reproducibility manifest — within-event competitive balance (Paper S1)

- Source data snapshot date (raw scoreboards): 2026-05-11
- Pipeline: `build_s1.py` -> `event_balance.csv`; `analyze_s1_full.py` -> `results_s1.json` + `figs/` + `tables/`. Deterministic given the fixed seed (20260622).
- Environment: Python 3.13, numpy 2.3, pandas 2.3, scipy 1.18, statsmodels 0.14.6, matplotlib 3.10.
- SHA-256 of every file in this repository is listed below; hashes are byte-stable (`.gitattributes` disables line-ending conversion).

### Raw input scoreboards (public CTFtime; NOT redistributed here)

| file | bytes | sha256 |
|---|---|---|
| `event_scores_enriched.csv` | 30,423,658 | `bf2fa4963f2a204af26d40f88753f533a5204bd6a066aa7d61fd60e661419c68` |
| `event_scoreboard_audit.csv` | 173,603 | `87f3c95f86d2e86d7c6f9083c37cd7a524ac2d4ade4103d572ff9d8de779ff47` |

### Included input table

| file | bytes | sha256 |
|---|---|---|
| `data/events_master.csv` | 273,623 | `a6e24a3bca8f25d40cd3811dbe50be218a747905a3ba49c8267fc3319ea1f6b0` |

### Derived outputs

| file | bytes | sha256 |
|---|---|---|
| `code/derived/event_balance.csv` | 530,011 | `16e5312a40654188243c19db00c61ab56351de2164e3465b8a06d827dac65ae0` |
| `code/derived/results_s1.json` | 48,097 | `061be121f6eee9afed0d9430998688658e746f53ef82ec949e75bd3202bcec83` |
| `code/derived/tail_per_event.csv` | 115,255 | `f9c2b51af16cc8d1c8d5bf1299d38db569f6dc49f4cecd0580d30bcb4e20098b` |

### Analysis code

| file | bytes | sha256 |
|---|---|---|
| `code/build_s1.py` | 4,949 | `504bbea6b17e9a9b694036632c227ccc65e4b67b3b2631d59d5122d52275c43b` |
| `code/analyze_s1_full.py` | 63,561 | `be65434a0a05487774c918d94be1cf4bc3ebfb20d8c1d912974587f1a4674e20` |
| `code/diagnose_s1.py` | 5,379 | `4f6096f54fcdcb5267062af71a7be1496b1cf73852bd5a4f3f71b399fe6ac97d` |
| `code/make_repro_manifest.py` | 2,927 | `301637e0bc68551290b3ef2fc7041bb99ec1f7a6189fcd32e57d7a604780361b` |

> The raw per-team scoreboards are public and were collected from CTFtime (https://ctftime.org); they are large and are not redistributed. The per-event balance table `event_balance.csv` is the new derived artifact introduced by this paper; `results_s1.json` holds every reported number.
