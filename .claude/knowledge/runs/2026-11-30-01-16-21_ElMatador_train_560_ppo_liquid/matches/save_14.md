# train_560 save_14 (and save_11) — game match

Run 560 (`8be10f68`, hit-probability potential, no aim mask), saves 11 and 14 (D ≤ 650). Binary
`build/arenai_agent/arenai_agent_match` built 00:53 with the run's train binary (same build). Sides 1000 / 500, 8 matches,
seeds 0-7. References: 558 s11/s14 (aim mask), 557 s14 (no mask, 7-block vision; labelled « canon bas »).
Confounded vs both (see `../analysis.md`); one seed.

## Worse first (side 1000 / side 500, mean over 8 matches)

| measure | 560 s11 | 560 s14 | 558 s11 | 558 s14 | 557 s14 |
|---|---|---|---|---|---|
| hit / shell | 0.06 / 0.12 | 0.09 / 0.17 | 0.17 / 0.23 | **0.24 / 0.32** | 0.18 / 0.30 |
| kills / tank | 0.05 / 0.10 | 0.06 / 0.17 | 0.12 / 0.25 | 0.12 / 0.35 | **0.18 / 0.39** |
| tanks without a hit | 0.91 / 0.77 | 0.82 / 0.71 | 0.75 / 0.57 | **0.66 / 0.42** | 0.79 / 0.50 |
| armed < 5° of a target | 0.05 / 0.11 | 0.05 / 0.10 | **0.16 / 0.28** | 0.09 / 0.17 | 0.06 / 0.09 |
| time alive dry | 0.79 / 0.80 | 0.65 / 0.71 | 0.59 / 0.77 | **0.34** / 0.71 | 0.51 / **0.67** |
| matches ending all_dry | 0.38 / 0.88 | 0.75 / 1.00 | **0.00** / 0.62 | **0.00** / 0.38 | **0.00 / 0.00** |
| alive dry at 10 s | 0.32 / 0.53 | **0.09 / 0.19** | 0.29 / 0.64 | 0.19 / 0.38 | 0.17 / 0.34 |
| gun elevation armed (°) | −26 / −11 | +17 / +2 | +3 / +2 | +6 / +4 | −8 / −11 |

- Combat: 560 s14 hit/shell and kills/tank below every reference on both sides, beyond both sds (side 500 hit/shell
  0.17 ± 0.08 vs 0.32 ± 0.04).
- Reste dangereux: fewer dry at 10 s at s14 (no dump), but the reserve is spent without hits — all_dry ends 6/8
  and 8/8 matches, time alive dry above 558 s14.
- Gun hold unstable: s11 low (−26°), s14 high (+17° side 1000), not the 558 level gun.
- s11 → s14: improves on every combat row, still below 558 s11.

## Prediction

The developer would judge 560 s14 worse than 558 s14 and 557 s14: tanks fire without hitting and end dry.
Labels check: 557 s14 « canon bas » ↔ −8 / −11° armed — consistent. One seed; potential not isolated.
