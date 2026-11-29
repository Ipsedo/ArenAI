# 557 save_14 — game-rule match vs 557 save_11 and 556 save_17 (2026-11-27)

Run 557, save_14 ≈ 378 k, D 850. Binary `build/arenai_agent/arenai_agent_match` (working tree = `c6177f2a`, hatched).
8 matches, seeds 0-7, sides 1000 / 500. References played earlier with the same sides and seeds. One seed per run.
The developer played save_14 the same day (« tourne de la tourelle, le canon bas, ne vise que de près des fois »).

| measure (side 1000 / 500) | 557 s14 | 557 s11 | 556 s17 |
|---|---|---|---|
| armed within 5° of a target | **0.06** / 0.09 | 0.04 / 0.05 | 0.05 / **0.12** |
| alive dry at 10 s | 0.17 / 0.34 | **0.14** / **0.20** | 0.27 / 0.48 |
| alive dry at 30 s | 0.30 / 0.47 | **0.17** / **0.32** | 0.51 / 0.75 |
| time alive dry | 0.51 / 0.67 | **0.23** / **0.40** | 0.74 / 0.76 |
| armed at end / tanks | 0.26 / 0.12 | **0.55** / **0.34** | 0.04 / 0.02 |
| player impacts received | **9.5** / **13.0** | 4.8 / 8.5 | 7.3 / 7.3 |
| touches / tank | 2.07 / **4.77** | 1.78 / 4.45 | **2.49** / 3.54 |
| kills / tank | 0.18 / **0.39** | 0.16 / 0.38 | **0.20** / 0.29 |
| hit / shell | 0.18 / 0.30 | **0.23** / **0.34** | 0.18 / 0.22 |
| tanks without a hit | 0.79 / 0.50 | 0.83 / 0.59 | **0.64** / **0.48** |
| armed gun < −5° | 0.68 / **0.65** | 0.81 / 0.80 | 0.71 / 0.72 |
| armed gun elevation, median (°) | **−8.3** / **−11.1** | −15.3 / −14.2 | −11.3 / −13.8 |

## Worse than 557 s11

- **Stays dangerous**: time alive dry 0.51 / 0.67 vs 0.23 / 0.40 (beyond sd), dry at 30 s 0.30 / 0.47 vs 0.17 / 0.32.
  It fires more (11.0 vs 7.5 shells/tank at side 1000) at a lower hit/shell.

## Better

- Player hit earlier and more (9.5 / 13 impacts; first impact 1.4 s at side 1000). Gun less low (−8° vs −15°), still
  0.65-0.68 of armed time below −5°.

Prediction: not good — reserve emptied faster than s11, 79 % of tanks without a hit at side 1000; gun low and far
targets not engaged (`probes/save_14.md`).
