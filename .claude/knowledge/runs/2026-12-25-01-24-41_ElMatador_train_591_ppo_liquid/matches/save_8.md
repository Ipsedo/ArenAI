# Run 591, save_8 — game match against 590 and 580 at 216 k (2026-12-25)

| | |
|---|---|
| save | save_8 (215 760), 582's code (`952d78a9`): training sides drawn in 250–445 m, guns north at the first observation |
| binary | `outputs/train_591_ppo_liquid/match_bin/`, built 2026-12-25 at `952d78a9` with that commit's own `match.cpp` |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 591 |
| exports | `outputs/train_591_ppo_liquid/matches/save_8_side{1000,500}_*` |
| question, decision rule | those of [save_5](save_5.md) |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 591 s8 (216 k) | 591 s5 (135 k) | 590 s8 (216 k) | 580 s7 (189 k) | 580 s11 (297 k) |
|---|---|---|---|---|---|
| alive dry at 10 s (↓) | **0.43 ± 0.18** / 0.59 ± 0.14 | 0.73 ± 0.07 / 0.83 ± 0.11 | 1.00 ± 0.00 / 0.99 ± 0.03 | 0.56 ± 0.19 / 0.63 ± 0.12 | 0.53 ± 0.10 / **0.58 ± 0.18** |
| alive dry at 30 s (↓) | **0.61 ± 0.18** / 0.75 ± 0.11 | 0.85 ± 0.07 / 0.92 ± 0.05 | match over | 0.72 ± 0.15 / 0.77 ± 0.12 | 0.73 ± 0.08 / **0.72 ± 0.09** |
| matches ending all dry (↓) | 0.88 / **0.62** | 0.88 / 1.00 | 1.00 / 1.00 | **0.38** / 0.75 | 0.62 / 0.88 |
| match length (s) | 153 / 158 | 106 / 70 | 19 / 18 | 254 / 144 | 193 / 154 |
| armed with the gun under 5° of a target (↑) | 0.11 / 0.18 | 0.09 / 0.17 | **0.22** / **0.38** | 0.14 / 0.27 | 0.08 / 0.17 |
| hit / shell (↑) | **0.10** / **0.26** | 0.03 / 0.07 | 0.01 / 0.12 | 0.05 / 0.21 | 0.07 / 0.25 |
| hits / tank (↑) | **1.34** / 4.64 | 0.38 / 0.90 | 0.16 / 1.74 | 0.66 / 3.67 | 0.95 / **5.00** |
| kills / tank (↑) | **0.11** / **0.34** | 0.02 / 0.04 | 0.02 / 0.12 | 0.02 / 0.22 | 0.06 / 0.30 |
| tanks without a hit (↓) | **0.85** / 0.55 | 0.95 / 0.72 | 0.99 / 0.78 | 0.94 / 0.66 | 0.90 / **0.46** |
| armed gun < −5° (↓) | 0.58 / 0.50 | 0.58 / 0.56 | **0.10** / **0.09** | 0.41 / 0.25 | 0.74 / 0.64 |
| armed gun elevation, median (°) | −10.0 / −10.6 | −15.9 / −15.5 | 1.6 / 0.8 | −3.8 / −1.7 | |
| turret commands in one direction | 0.74 / 0.69 | 0.63 / 0.60 | 0.62 / 0.59 | 0.72 / 0.66 | 0.74 / 0.70 |
| turret \|command\|, median | 0.27 / 0.16 | 0.09 / 0.07 | 0.14 / 0.13 | 0.39 / 0.31 | 0.45 / 0.37 |

## Reading

- Worse than 590: the armed gun points under −5° half of the time (0.58 / 0.50 against 0.10 / 0.09) and stands
  under 5° of a target half as often (0.11 / 0.18 against 0.22 / 0.38); the turret sweeps one way as 580's does
  (0.74 / 0.69 of the commands).
- The guard is met: 0.26 ± 0.04 hit per shell at side 500, 580's level (0.21 at 189 k, 0.25 at 297 k).
- The reserve is kept as 580 keeps it: 0.43 / 0.59 of the living tanks dry at 10 s, against 590's 1.00 / 0.99
  beyond the sd of both columns, within 580's (0.56 / 0.63 at 189 k, 0.53 / 0.58 at 297 k). One seed.
- Rule at save_8: in the « born-laid guns » band (under 0.80) with the guard met; read at 297 k (save_11).
- The idle player is killed in 4 of 8 matches at each side (590: 1 and 2 of 8).
- Training at 200–216 k: `ep` 12.3 s (10.7 at 120–135 k), hit per shell 0.29, 1.9 shots per second. The episode
  length does not separate 591 from 590 (14.4 s at 210–225 k) while the game match does.

## Prediction, labels

- 591 save_8 in the game: about half of the tanks still armed after 10 s, hits from close, guns often low and a
  one-way turret sweep, as 580.
- No label on this save; the reading leaves the ranking of the labelled checkpoints as it was.
