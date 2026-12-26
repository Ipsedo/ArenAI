# Run 591, save_19 — game match against 580 at 513 k (2026-12-26)

| | |
|---|---|
| save | save_19 (≈ 513 k), 582's code (`952d78a9`): training sides drawn in 250–445 m, guns north, no curriculum |
| binary | `outputs/train_591_ppo_liquid/match_bin/`, as [save_11](save_11.md) |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, the two sides played at once, no training on the GPU |
| exports | `outputs/train_591_ppo_liquid/matches/save_19_side{1000,500}_*` |
| decision rule (written before) | dry at 10 s under 580's beyond both sds, with 0.19 hit per shell or more at side 500 ⟹ extending 591 is proposed; above beyond both sds ⟹ the lead stops; else undecided, the developer chooses |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 591 s19 (513 k) | 580 s19 (513 k) | 591 s11 (297 k) |
|---|---|---|---|
| alive dry at 10 s (↓) | **0.34 ± 0.08** / **0.33 ± 0.15** | 0.40 ± 0.14 / 0.42 ± 0.17 | 0.69 ± 0.19 / 0.78 ± 0.08 |
| alive dry at 30 s (↓) | **0.53 ± 0.09** / 0.71 ± 0.15 | 0.54 ± 0.14 / **0.60 ± 0.17** | 0.86 ± 0.05 / 0.91 ± 0.06 |
| matches ending all dry (↓) | **0.00** / 0.38 | **0.00** / **0.00** | 0.75 / 1.00 |
| armed with the gun under 5° of a target (↑) | 0.16 / 0.18 | **0.18** / 0.21 | **0.18** / **0.33** |
| hit / shell (↑) | **0.17 ± 0.07** / 0.34 ± 0.05 | 0.10 ± 0.07 / **0.35 ± 0.06** | 0.04 / 0.22 |
| kills / tank (↑) | **0.16 ± 0.09** / **0.50 ± 0.15** | 0.05 ± 0.07 / 0.40 ± 0.15 | 0.03 / 0.20 |
| tanks without a hit (↓) | **0.76 ± 0.10** / 0.41 ± 0.13 | 0.86 ± 0.06 / **0.38 ± 0.13** | 0.94 / 0.55 |
| armed gun < −5° (↓) | 0.27 / 0.20 | 0.18 / **0.15** | **0.14** / 0.16 |
| turret commands in one direction | 0.78 / 0.72 | 0.80 / 0.71 | 0.62 / 0.60 |
| turret \|command\|, median | 0.55 / 0.42 | 0.58 / 0.47 | 0.16 / 0.13 |

## Reading

- Worse than its own save_11: the fast one-way sweep is there, at 580's level (0.55 / 0.42 against 0.16 / 0.13).
- Rule: undecided. The reserve gap with 580 is 0.06 / 0.09, inside the match sds; the guard is met (0.34).
- Beyond both sds, 591 improved from 297 k to 513 k on the reserve at both sides, and on hit per shell at side 500.
- Above the 0.30 that sends a save to the developer's play, at both sides.
- Small sides with guns north reach 580's reading at equal steps without a curriculum. One seed.

## Prediction, labels

- In the game: a third of the living tanks dry at 10 s, turret sweeping without stopping.
- No label on this save; the ranking of the labelled checkpoints is unchanged.

`ev=952d78a9 on=reward,episode,curriculum,match`
