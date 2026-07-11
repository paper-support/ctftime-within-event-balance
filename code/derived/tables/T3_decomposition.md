# T3. Decomposition of the (2011, 2015)->(2021, 2025) change

## winner_margin
- mean (2011, 2015) = 0.1100 (n=173); mean (2021, 2025) = 0.1058 (n=1058); Delta = -0.0042
- NET CHANGE NEGLIGIBLE; report levels (offsetting forces): composition(endow) -0.0236, structure(coef) +0.0210, interaction -0.0016
- Field-size composition pressure (would lower it): -0.0025

## score_gini
- mean (2011, 2015) = 0.5312 (n=173); mean (2021, 2025) = 0.6071 (n=1058); Delta = +0.0758
- Threefold: composition(endow) +0.0844 (111%), structure(coef) +0.0166, interaction -0.0252
- Field-size-only composition: +0.0818 (108% of Delta)
- DFL reweight composition share: 106%

## score_gini composition shares (variants)
- threefold endowments: 111% | twofold pooled: 84% | field-only: 108% | DFL: 106% | format-excluded: 110%

## window sensitivity (score_gini composition share)

| window | Delta | composition share | field-only | n_early | n_late |
|---|---|---|---|---|---|
| 2011-2015_vs_2021-2025 | +0.0758 | 111% | 108% | 173 | 1058 |
| 2011-2013_vs_2023-2025 | +0.0793 | 64% | 72% | 76 | 682 |
| 2011-2016_vs_2019-2024 | +0.0765 | 88% | 89% | 249 | 1138 |
| 2014-2017_vs_2020-2023 | +0.0612 | 94% | 79% | 269 | 779 |

- Window format counts: early {'Jeopardy': 141, 'Attack-Defense': 33, 'Hack quest': 2}, late {'Jeopardy': 997, 'Attack-Defense': 53, 'Hack quest': 8}
- Within-Jeopardy (within-format, removes cross-format scoring heterogeneity): gini log_field +0.0545 (z=14.9), gini composition share 116%

## format gap: raw vs conditioned on field size
- winner_margin: raw AD-Jeopardy gap +0.1219, adjusted coef +0.0809 (p=0.000), 66% survives conditioning
- score_gini: raw AD-Jeopardy gap -0.1816, adjusted coef -0.0340 (p=0.073), 19% survives conditioning
