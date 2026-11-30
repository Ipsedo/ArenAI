# 557 save_21 — game-rule match vs 557 save_14 and 558 saves 14 / 21 (2026-11-30)

Run 557, save_21 ≈ 567 k, D 1000 (reached at ≈ 465 k, CSV kill ≈ 24 held). Binary
`/home/samuel/CLionProjects/arenai_wt_557/build/arenai_agent/arenai_agent_match` built 2026-11-30 from the worktree at
`617269ca` (run's launch commit; `match.cpp` of that commit). 8 matches, seeds 0-7, sides 1000 / 500, no training on the
GPU (≈ 4 min per side). References played earlier on the same seeds. One seed per run.

| measure (side 1000 / 500) | 557 s21 | 557 s14 | 558 s21 | 558 s14 |
|---|---|---|---|---|
| armed within 5° of a target | 0.06 / 0.13 | 0.06 / 0.09 | **0.20** / **0.27** | 0.09 / 0.17 |
| alive dry at 10 s | 0.32 / 0.43 | 0.17 / 0.34 | **0.05** / **0.12** | 0.19 / 0.38 |
| alive dry at 30 s | 0.57 / 0.70 | 0.30 / 0.47 | **0.07** / **0.27** | 0.27 / 0.63 |
| time alive dry | 0.71 / 0.73 | 0.51 / 0.67 | **0.17** / **0.48** | 0.34 / 0.71 |
| armed at end / tanks | 0.11 / 0.02 | 0.26 / 0.12 | **0.66** / **0.26** | 0.52 / 0.10 |
| matches ending all dry | 0.38 / 0.75 | **0** / **0** | **0** / **0** | **0** / 0.38 |
| player impacts received | **11.0** / 10.6 | 9.5 / **13.0** | 5.5 / 6.6 | 5.1 / 10.3 |
| player 1st impact (s) | 3.5 / **1.5** | **1.4** / 10.3 | 74 / 36 | 3.5 / 5.9 |
| touches / tank | **2.26** / 5.05 | 2.07 / 4.77 | 1.59 / 3.45 | 1.95 / **6.13** |
| kills / tank | **0.20** / 0.37 | 0.18 / **0.39** | 0.12 / 0.19 | 0.12 / 0.35 |
| shells / tank | 13.0 / 17.3 | 11.0 / 15.7 | 5.4 / 12.9 | 8.0 / 19.4 |
| hit / shell | 0.17 / 0.29 | 0.18 / 0.30 | **0.33** / 0.26 | 0.24 / **0.32** |
| tanks without a hit | 0.77 / 0.50 | 0.79 / 0.50 | 0.80 / 0.55 | **0.66** / **0.42** |
| armed gun < −5° | 0.80 / 0.68 | 0.68 / 0.65 | 0.03 / **0.04** | **0.01** / 0.06 |
| armed gun elevation, median (°) | −20.7 / −11.9 | −8.3 / −11.1 | 3.4 / 2.8 | 5.6 / 4.5 |

## Worse than 557 s14

- **Stays dangerous**: alive dry at 30 s 0.57 ± 0.16 / 0.70 ± 0.17 vs 0.30 ± 0.12 / 0.47 ± 0.18 (beyond sd at side 1000);
  3 of 8 matches at side 1000 and 6 of 8 at side 500 end with every living tank dry (none at s14).
- **Hold**: armed gun lower at side 1000 (median −20.7° vs −8.3°, share below −5° 0.80 vs 0.68).

## Not different (within sd)

On-target armed time, touches / tank, kills / tank, hit / shell, tanks without a hit.

## Reading

The train-rule progress of 557 between s14 and s21 (probe: return of an aligned state at 100-200 m 0.30 → 1.41,
hit/shell there 0.05 → 0.14, CSV kill ≈ 24 at D 1000) does not appear under game rules: same hits and kills, reserve
emptied sooner. Prediction of the developer's verdict: not good, same « canon bas, ne vise que de près » as s14 and
dry sooner. Labels check: 557 s14 labelled « tourne de la tourelle le canon bas et ne vise que de près des fois » —
both 557 columns show the low gun and on-target 0.06; 553 s36 not replayed. Consistent.
