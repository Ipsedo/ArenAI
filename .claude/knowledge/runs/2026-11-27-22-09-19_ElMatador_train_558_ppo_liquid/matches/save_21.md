# 558 saves 11 / 14 / 21 — game-rule match vs 557 saves 11 / 14 (2026-11-28)

Run 558: s11 ≈ 300 k D 750, s14 ≈ 380 k D 850, s21 ≈ 570 k D 900 (stall). Binary `build/arenai_agent/arenai_agent_match`
(21:42, = `5f3a41fe`). 8 matches, seeds 0-7, sides 1000 / 500; 557 references played 2026-11-27 on the same seeds with
their own binary. 557 s21 not played (7-block binary no longer built). One seed per run. Training running on the GPU.

| measure (side 1000 / 500) | 558 s11 | 558 s14 | 558 s21 | 557 s11 | 557 s14 |
|---|---|---|---|---|---|
| armed within 5° of a target | 0.16 / **0.28** | 0.09 / 0.17 | **0.20** / 0.27 | 0.04 / 0.05 | 0.06 / 0.09 |
| alive dry at 10 s | 0.29 / 0.64 | 0.19 / 0.38 | **0.05** / **0.12** | 0.14 / 0.20 | 0.17 / 0.34 |
| alive dry at 30 s | 0.49 / 0.83 | 0.27 / 0.63 | **0.07** / **0.27** | 0.17 / 0.32 | 0.30 / 0.47 |
| time alive dry | 0.59 / 0.77 | 0.34 / 0.71 | **0.17** / 0.48 | 0.23 / **0.40** | 0.51 / 0.67 |
| armed at end / tanks | 0.27 / 0.03 | 0.52 / 0.10 | **0.66** / 0.26 | 0.55 / **0.34** | 0.26 / 0.12 |
| player impacts received | 6.6 / 6.6 | 5.1 / 10.3 | 5.5 / 6.6 | 4.8 / 8.5 | **9.5** / **13.0** |
| player 1st impact (s) | 6.6 / 4.2 | 3.5 / 5.9 | 74 / 36 | 6.9 / **2.5** | **1.4** / 10.3 |
| touches / tank | 1.74 / 3.66 | 1.95 / **6.13** | 1.59 / 3.45 | 1.78 / 4.45 | **2.07** / 4.77 |
| kills / tank | 0.12 / 0.25 | 0.12 / 0.35 | 0.12 / 0.19 | 0.16 / 0.38 | **0.18** / **0.39** |
| shells / tank | 9.99 / 15.8 | 7.95 / 19.4 | 5.37 / 12.9 | 7.52 / 12.8 | 11.0 / 15.7 |
| hit / shell | 0.17 / 0.23 | 0.24 / 0.32 | **0.33** / 0.26 | 0.23 / **0.34** | 0.18 / 0.30 |
| tanks without a hit | 0.75 / 0.57 | **0.66** / **0.42** | 0.80 / 0.55 | 0.83 / 0.59 | 0.79 / 0.50 |
| armed gun < −5° | 0.04 / 0.08 | **0.01** / 0.06 | 0.03 / **0.04** | 0.81 / 0.80 | 0.68 / 0.65 |
| armed gun elevation, median (°) | 2.9 / 1.7 | 5.6 / 4.5 | 3.4 / 2.8 | −15.3 / −14.2 | −8.3 / −11.1 |

Worse first:
- s21 kills / tank at side 500 0.19 ± 0.09 vs 557 0.38-0.39 (beyond sd); side 1000 0.12 vs 0.16-0.18 (within sd).
  s21 fires 5.4 / 12.9 shells per tank (557 s14 11.0 / 15.7): the CSV fire collapse shows in game.
- s21 player first impact 74 / 36 s vs 1-10 s: slow to engage the idle player.
- s11 dumps its reserve (dry at 30 s 0.49 / 0.83, worst of all); s14 still dries faster than 557 s11.

Better: on-target armed time ×3-5 vs 557 at every save (0.16-0.20 vs 0.04-0.06 side 1000); gun level (median +2 to +6°,
< −5° share ≤ 0.08 vs 0.65-0.81) — the « canon bas » of 557 s14 is gone; s21 holds its reserve best (dry at 10 s
0.05 / 0.12).

Trajectory s11 → s21: aim and gun hold stable; reserve from dumped to conserved; firing and kills down at s21.
Prediction of the developer's verdict on s21: turret tracks targets, gun level, but too passive — few shots, fewer kills
at close range than 557; s14 the most aggressive (touches 6.1 at side 500, best) but dries at 30 s 0.63.
Labels check: 557 s14 labelled « canon bas, ne vise que de près » — table shows 557 s14 gun −8/−11°, on-target
0.06/0.09: consistent. Reference 552 s41 not replayed today.
