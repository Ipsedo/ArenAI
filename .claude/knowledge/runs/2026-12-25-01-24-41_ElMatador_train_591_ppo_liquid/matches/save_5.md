# Run 591, save_5 — game match against 590 and 580 at 135 k (2026-12-25)

| | |
|---|---|
| save | save_5 (134 850), 582's code (`952d78a9`): training sides drawn in 250–445 m, guns north at the first observation |
| binary | `outputs/train_591_ppo_liquid/match_bin/`, built 2026-12-25 at `952d78a9` with that commit's own `match.cpp`; training binary `cmake-build-582/` |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 591 |
| exports | `outputs/train_591_ppo_liquid/matches/save_5_side{1000,500}_*` |
| question | test D of the formulation plan: do the born-laid guns, the one variable against 590, make a run empty its reserve? |
| decision rule | living tanks dry at 10 s under 0.80 by 297 k ⟹ the born-laid guns; 0.95 or more ⟹ neither the sides nor the guns alone; valid only if 591 hits in a match as 580 does (0.19–0.25 hit per shell at side 500) |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 591 s5 (135 k) | 590 s5 (135 k) | 580 s5 (135 k) |
|---|---|---|---|
| alive dry at 10 s (↓) | 0.73 ± 0.07 / 0.83 ± 0.11 | 1.00 ± 0.00 / 0.99 ± 0.03 | **0.72 ± 0.12** / **0.65 ± 0.16** |
| alive dry at 30 s (↓) | 0.85 ± 0.07 / 0.92 ± 0.05 | match over | **0.80 ± 0.11** / **0.79 ± 0.14** |
| matches ending all dry (↓) | 0.88 / 1.00 | 1.00 / 1.00 | **0.25** / **0.88** |
| match length (s) | 106 / 70 | 16 / 16 | 286 / 112 |
| armed with the gun under 5° of a target (↑) | 0.09 / 0.17 | **0.21** / **0.35** | 0.18 / 0.28 |
| hit / shell (↑) | **0.03** / 0.07 | 0.01 / 0.09 | 0.02 / **0.19** |
| kills / tank (↑) | **0.02** / 0.04 | 0.01 / 0.08 | **0.02** / **0.17** |
| tanks without a hit (↓) | **0.95** / 0.72 | 0.98 / 0.81 | **0.95** / **0.59** |
| shells fired / tank | 10.7 / 11.7 | 10.3 / 12.6 | 9.9 / 15.8 |
| armed gun < −5° (↓) | 0.58 / 0.56 | **0.12** / **0.08** | 0.31 / 0.24 |
| armed gun elevation, median (°) | −15.9 / −15.5 | 0.9 / 0.4 | −2.8 / −1.1 |
| turret commands in one direction | 0.63 / 0.60 | 0.60 / 0.59 | 0.65 / 0.64 |
| turret \|command\|, median | 0.09 / 0.07 | 0.11 / 0.14 | 0.18 / 0.18 |

## Reading

- Worse than both references: the armed gun points under −5° over half of the time (0.58 / 0.56 against
  0.12 / 0.08 and 0.31 / 0.24), and stands under 5° of a target half as often as 590's (0.09 / 0.17).
- The guard is not met at this save: 0.07 hit per shell at side 500, under 590's 0.09 and 580's 0.19.
- The reserve is not emptied at 10 s: 0.73 / 0.83 of the living tanks are dry, under 590 beyond the sd of both
  columns (1.00 / 0.99) and at 580's level at side 1000 (0.72), above it at side 500 (0.65). One seed.
- Training at 120–135 k: `ep` 10.7 s, hit per shell 0.24, 1.8 shots per second.

## Prediction, labels

- 591 save_5 in the game: guns held low, few hits, a part of the tanks still armed after 10 s.
- No label on this save; the reading leaves the ranking of the labelled checkpoints as it was.
