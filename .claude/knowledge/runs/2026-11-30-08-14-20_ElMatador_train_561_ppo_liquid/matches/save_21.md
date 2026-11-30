# train_561 save_21 — game match, decision rule P10

Run 561 (`bff34760`, 557 + hit-probability potential, one seed), save 21 (567 k, D 1000). Binary
`build/arenai_agent/arenai_agent_match`, same code as the run. Sides 1000 / 500, 8 matches, seeds 0-7.
Reference: 557 s21 and s14 (same sides, seeds). Rule P10 (`docs/decisions.md` 2026-11-30): potential kept only if
hit/shell and kills/tank exceed 557 beyond both sds on both sides at s14 and s21, without more living tanks dry at
10 s / 30 s.

## Worse first (side 1000 / side 500, mean ± sd over 8 matches)

| measure | 561 s21 | 557 s21 | 561 s14 | 557 s14 |
|---|---|---|---|---|
| kills / tank | **0.24 ± 0.13 / 0.46 ± 0.10** | 0.20 ± 0.07 / 0.37 ± 0.11 | 0.18 / 0.36 | 0.18 / 0.39 |
| hit / shell | **0.27 ± 0.09 / 0.38 ± 0.07** | 0.17 ± 0.04 / 0.29 ± 0.05 | 0.18 / 0.29 | 0.18 / 0.30 |
| alive dry at 10 s | **0.16 / 0.21** | 0.32 / 0.43 | 0.25 / 0.35 | 0.17 / 0.34 |
| alive dry at 30 s | **0.28 / 0.37** | 0.57 / 0.70 | 0.37 / 0.60 | 0.30 / 0.47 |
| time alive dry | **0.45 / 0.48** | 0.71 / 0.73 | 0.62 / 0.75 | 0.51 / 0.67 |
| matches ending all_dry | **0 / 0** | 3 / 6 | 0 / 1 | 0 / 0 |
| armed < 5° of a target | **0.13** / 0.12 | 0.06 / **0.13** | 0.12 / 0.13 | 0.06 / 0.09 |
| armed gun < −5° | **0.08 / 0.10** | 0.80 / 0.68 | 0.12 / 0.08 | 0.68 / 0.65 |
| player killed | **0.25** / **0.50** | 0.75 / 0.62 | 0.75 / 1.00 | 0.62 / 0.75 |

- Worse: nothing at s21 beyond sds. Kills/tank gain within sds on both sides (+0.04 vs sds 0.13 / 0.07; +0.09 vs
  0.10 / 0.11). Hits the idle player less (killed 0.25 vs 0.75 side 1000, within sds).
- Better beyond both sds: hit/shell on both sides; dry at 10 s / 30 s and time alive dry on both sides; no all_dry
  end (557 s21: 3/8, 6/8).
- Trajectory: 561 improves s14 → s21 on every combat and reserve row; 557 regresses s14 → s21 (dries sooner,
  gun −21°). 561 s21 also above 557's best save (s14) on hit/shell side 500 beyond sds and on reserve.
- P10 literally: not met — kills/tank not beyond sds at s21, and s14 equal to 557 on combat. Decision returned to
  the developer.

## Prediction

The developer would judge 561 s21 better than 557 s21 and 557 s14: level gun, more accurate, keeps its reserve,
never ends dry; kill gain modest. One seed.

## Labels check

557 s14 « canon bas »: −8 / −11° armed, consistent. No label on 557 s21 or 561.
