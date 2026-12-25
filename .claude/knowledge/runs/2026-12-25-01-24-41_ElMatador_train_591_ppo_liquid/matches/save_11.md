# Run 591, save_11 — game match against 590 and 580 at 297 k (2026-12-25)

| | |
|---|---|
| save | save_11 (296 670), 582's code (`952d78a9`): training sides drawn in 250–445 m, guns north at the first observation |
| binary | `outputs/train_591_ppo_liquid/match_bin/`, built 2026-12-25 at `952d78a9` with that commit's own `match.cpp` |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 591 |
| exports | `outputs/train_591_ppo_liquid/matches/save_11_side{1000,500}_*` |
| question, decision rule | those of [save_5](save_5.md); the rule is read at this save |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 591 s11 (297 k) | 591 s8 (216 k) | 590 s11 (297 k) | 580 s11 (297 k) |
|---|---|---|---|---|
| alive dry at 10 s (↓) | 0.69 ± 0.19 / 0.78 ± 0.08 | **0.43 ± 0.18** / 0.59 ± 0.14 | 1.00 ± 0.00 / 0.99 ± 0.03 | 0.53 ± 0.10 / **0.58 ± 0.18** |
| alive dry at 30 s (↓) | 0.86 ± 0.05 / 0.91 ± 0.06 | **0.61 ± 0.18** / 0.75 ± 0.11 | match over | 0.73 ± 0.08 / **0.72 ± 0.09** |
| matches ending all dry (↓) | 0.75 / 1.00 | 0.88 / **0.62** | 1.00 / 1.00 | **0.62** / 0.88 |
| match length (s) | 184 / 40 | 153 / 158 | 15 / 18 | 193 / 154 |
| armed with the gun under 5° of a target (↑) | 0.18 / 0.33 | 0.11 / 0.18 | **0.26** / **0.40** | 0.08 / 0.17 |
| hit / shell (↑) | 0.04 / 0.22 | **0.10** / **0.26** | 0.01 / 0.13 | 0.07 / 0.25 |
| hits / tank (↑) | 0.46 / 3.56 | **1.34** / 4.64 | 0.16 / 1.73 | 0.95 / **5.00** |
| kills / tank (↑) | 0.03 / 0.20 | **0.11** / **0.34** | 0.02 / 0.11 | 0.06 / 0.30 |
| tanks without a hit (↓) | 0.94 / 0.55 | **0.85** / 0.55 | 0.98 / 0.76 | 0.90 / **0.46** |
| idle player killed | 0.12 / 0.12 | 0.50 / 0.50 | 0.12 / 0.38 | 0.25 / 0.38 |
| armed gun < −5° (↓) | 0.14 / 0.16 | 0.58 / 0.50 | **0.06** / **0.05** | 0.74 / 0.64 |
| armed gun elevation, median (°) | 0.9 / 0.4 | −10.0 / −10.6 | 2.0 / 0.9 | −19.0 / −20.2 |
| turret commands in one direction | 0.62 / 0.60 | 0.74 / 0.69 | 0.60 / 0.56 | 0.74 / 0.70 |
| turret \|command\|, median | 0.16 / 0.13 | 0.27 / 0.16 | 0.13 / 0.11 | 0.45 / 0.37 |

## Reading

- Worse than its own save_8: the living tanks dry at 10 s went back up, 0.43 → 0.69 and 0.59 → 0.78, beyond the sd
  of both columns at each side; at side 500 every match ends all dry in 29–56 s (save_8: 5 of 8, 158 s); hits and
  kills per tank are down at both sides.
- Worse than 580 at side 500 on the reserve, beyond the sd of both columns (0.78 ± 0.08 against 0.58 ± 0.18);
  within it at side 1000 (0.69 ± 0.19 against 0.53 ± 0.10).
- Against 590 the reserve is kept beyond the sd of both columns at each side (0.69 / 0.78 against 1.00 / 0.99),
  with the guard met: 0.22 ± 0.05 hit per shell at side 500 (580: 0.25; guard 0.19–0.25).
- Rule, by its letter: under 0.80 at both sides at 297 k with the guard met ⟹ the born-laid guns. One seed. The
  margin is thin: side 500 stands at 0.78 ± 0.08, and the reading runs 0.73 / 0.83 → 0.43 / 0.59 → 0.69 / 0.78
  over saves 5, 8 and 11, not a descent.
- The low gun and the one-way sweep of save_8 are gone: armed gun under −5° 0.14 / 0.16 (save_8 0.58 / 0.50, 580
  0.74 / 0.64), turret commands in one direction 0.62 / 0.60 (0.74 / 0.69); the gun stands under 5° of a target
  twice as often as at save_8 (0.18 / 0.33).
- Training at 270–297 k: `ep` 15.5 s (590 13.9, 580 26.7), hit per shell 0.32 (590 0.37, 580 0.38), 1.7 shots per
  second.

## Prediction, labels

- 591 save_11 in the game: guns level and laid on a target a third of the armed time at side 500, a fifth to a
  third of the tanks still armed after 10 s, the reserve gone within a minute at side 500.
- No label on this save; the reading leaves the ranking of the labelled checkpoints as it was.
