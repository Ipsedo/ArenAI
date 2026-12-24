# Run 590, save_5 — game match against 588, 580 and 570 at 135 k (2026-12-24)

| | |
|---|---|
| save | save_5 (≈ 135 k), training sides drawn in 250–445 m (mean 340–360 m), guns born laid |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-24 at `f0d9c273`; the run's commit `a6ebaf68` adds archive notes only |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 590 |
| exports | `outputs/train_590_ppo_liquid/matches/save_5_side{1000,500}_*` |
| question | what keeps 588 from learning to keep its reserve: the training sides of 500–1000 m, or the born-laid guns? 590 = 588 with sides of 250–445 m |
| decision rule (training gate, read at saves 5, 8, 11) | living tanks dry at 10 s under 0.80 by 297 k ⟹ the sides; 0.95 or more ⟹ the born-laid guns; between ⟹ undecided; valid only if 590 hits in a match as 580 does (0.19–0.25 hit per shell at side 500) |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 590 s5 | 588 s5 | 580 s5 | 570 s5 |
|---|---|---|---|---|
| alive dry at 10 s (↓) | 1.00 ± 0.00 / 0.99 ± 0.03 | 1.00 ± 0.00 / 1.00 ± 0.00 | 0.72 ± 0.12 / 0.65 ± 0.16 | **0.61 ± 0.14** / **0.61 ± 0.11** |
| matches ending all dry (↓) | 1.00 / 1.00 | 1.00 / 1.00 | **0.25** / **0.88** | **0.25** / **0.88** |
| match length (s) | 16 / 16 | 15 / 18 | 286 / 112 | 260 / 114 |
| armed with the gun under 5° of a target (↑) | 0.21 / **0.35** | **0.24** / 0.34 | 0.18 / 0.28 | 0.22 / 0.25 |
| hit / shell (↑) | 0.01 / 0.09 | 0.01 / 0.08 | 0.02 / 0.19 | **0.07** / **0.21** |
| kills / tank (↑) | 0.01 / 0.08 | 0.01 / 0.07 | 0.02 / 0.17 | **0.05** / **0.18** |
| tanks without a hit (↓) | 0.98 / 0.81 | 0.98 / 0.88 | 0.95 / **0.59** | **0.90** / 0.62 |
| armed gun < −5° (↓) | 0.12 / 0.08 | **0.09** / 0.10 | 0.31 / 0.24 | 0.10 / **0.07** |
| turret commands in one direction | 0.60 / 0.59 | 0.59 / 0.59 | 0.65 / 0.64 | 0.54 / 0.54 |
| turret \|command\|, median | 0.11 / 0.14 | 0.03 / 0.03 | 0.18 / 0.18 | 0.12 / 0.17 |

## Reading

- 590 save_5 is 588 save_5: every living tank dry at 10 s (1.00 / 0.99), every match over all dry in 11–22 s, hit
  per shell 0.01 / 0.09 against 0.01 / 0.08. The small training sides did not bring 590 to where 580 and 570
  stood at the same step count (0.72 / 0.65 and 0.61 / 0.61, beyond both sds).
- Rule at save_5: in the « born-laid guns » band; the rule is read at 297 k (saves 8 and 11 to play).
- The validity guard as written is not met: 0.09 hit per shell at side 500 against 580's 0.19. 588 reads 0.08:
  a tank that empties its reserve in the first seconds of a match fires before it has laid its gun, so the
  match's hit per shell follows the emptied reserve and does not measure whether the tank can shoot. In
  training 590 hits 0.345 per shell at 120–135 k (580 0.293, 588 0.248, 582 0.007). Whether the guard is read
  on the training column is the developer's to decide.
- 590 differs from 588 by the turret alone: median command 0.11 / 0.14 against 0.03 / 0.03.

## Prediction, labels

- 590 save_5 in the game: the reserve gone in the first seconds, as 588.
- No label on this save; the reading leaves the ranking of the labelled checkpoints as it was.
