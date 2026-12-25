# Run 590, save_11 — game match against 588 and 580 at 297 k (2026-12-25)

| | |
|---|---|
| save | save_11 (≈ 297 k), training sides drawn in 250–445 m, guns born laid |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-24 at `f0d9c273`; the run's commit `a6ebaf68` adds archive notes only |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 590 |
| exports | `outputs/train_590_ppo_liquid/matches/save_11_side{1000,500}_*` |
| question, decision rule | those of [save_5](save_5.md): under 0.80 by 297 k ⟹ the training sides; 0.95 or more ⟹ the born-laid guns |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 590 s11 | 590 s8 (216 k) | 588 s11 | 580 s11 |
|---|---|---|---|---|
| alive dry at 10 s (↓) | 1.00 ± 0.00 / 0.99 ± 0.03 | 1.00 ± 0.00 / 0.99 ± 0.03 | 1.00 ± 0.00 / 1.00 ± 0.00 | **0.53 ± 0.10** / **0.58 ± 0.18** |
| matches ending all dry (↓) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | **0.62** / **0.88** |
| match length (s) | 15 / 18 | 19 / 18 | 18 / 19 | 193 / 154 |
| armed with the gun under 5° of a target (↑) | **0.26** / **0.40** | 0.22 / 0.38 | **0.26** / 0.39 | 0.08 / 0.17 |
| hit / shell (↑) | 0.01 / 0.13 | 0.01 / 0.12 | 0.01 / 0.11 | **0.07** / **0.25** |
| kills / tank (↑) | 0.02 / 0.11 | 0.02 / 0.12 | 0.00 / 0.09 | **0.06** / **0.30** |
| tanks without a hit (↓) | 0.98 / 0.76 | 0.99 / 0.78 | 0.98 / 0.83 | **0.90** / **0.46** |
| armed gun < −5° (↓) | 0.06 / **0.05** | 0.10 / 0.09 | **0.05** / **0.05** | 0.74 / 0.64 |
| turret commands in one direction | 0.60 / 0.56 | 0.62 / 0.59 | 0.69 / 0.65 | 0.74 / 0.70 |
| turret \|command\|, median | 0.13 / 0.11 | 0.14 / 0.13 | 0.05 / 0.06 | 0.45 / 0.37 |

## Reading

- Void under the validity guard, kept as written by the developer on 2026-12-25 (« Touche en match, tel
  qu'écrit »): the match's hit per shell at side 500 is 0.13, under 580's 0.19–0.25 (saves 5 / 8: 0.09 / 0.12).
  The test names neither the training sides nor the born-laid guns.
- The reading itself: 1.00 / 0.99 at 297 k, the rule's « born-laid guns » band; 590 never left 588's level (saves
  5, 8, 11), where 580 stood at 0.72 / 0.65, 0.56 / 0.63 and 0.53 / 0.58.
- The guard and the reading move together in every run played: 588 0.08–0.11 hit per shell at side 500 with 1.00
  dry at 10 s, 590 0.09–0.13 with 0.99, 580 0.19–0.25 with 0.65–0.58, 570 0.21–0.25 with 0.61–0.37.
- Training, 270–300 k: hit per shell 0.37 (580 0.38), `ep` 13.9 s (580 26.7 s), 2.15 shots per second (580 1.42);
  at 360–378 k `ep` 12.1 s against 580's 45.8 s.
- One seed per run.

## Prediction, labels

- 590 save_11 in the game: the reserve gone in the first seconds, as 588.
- No label on this save; the reading leaves the ranking of the labelled checkpoints as it was.
