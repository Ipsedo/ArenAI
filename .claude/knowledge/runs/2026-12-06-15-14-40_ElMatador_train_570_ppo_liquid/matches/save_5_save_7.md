# Run 570, save_5 and save_7 — game match at the step counts of 579 and 580 (2026-12-24)

| | |
|---|---|
| saves | save_5 (≈ 135 k, every training episode in bin 0, mean side 291 m), save_7 (≈ 189 k; bin 1 opened at 163.6 k) |
| binary | `outputs/train_570_ppo_liquid/match_bin/arenai_agent_match`, the one of 570's matches s9–s56 |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with a probe |
| exports | `outputs/train_570_ppo_liquid/matches/save_{5,7}_side{1000,500}_*` |
| question | when did 570 start keeping its shells: before 135 k, or between 135 k and 243 k? |
| decision rule (written before) | kept from the start ⟹ 570 s5 alive dry at 10 s 0.12–0.37 (as its later saves); learned later ⟹ 0.53–0.79 (as 579 and 580 at s5) |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 570 s5 | 579 s5 | 580 s5 | 570 s7 | 579 s7 | 580 s7 | 570 s9 |
|---|---|---|---|---|---|---|---|
| alive dry at 10 s (↓) | 0.61 ± 0.14 / 0.61 ± 0.11 | 0.78 ± 0.12 / 0.79 ± 0.10 | 0.72 ± 0.12 / 0.65 ± 0.16 | 0.39 ± 0.15 / 0.48 ± 0.13 | 0.30 ± 0.17 / 0.47 ± 0.15 | 0.56 ± 0.19 / 0.63 ± 0.12 | **0.20 ± 0.09** / **0.37 ± 0.14** |
| alive dry at 30 s (↓) | 0.82 / 0.80 | 0.96 / 1.00 | 0.80 / 0.79 | 0.56 / 0.71 | 0.59 / 0.76 | 0.72 / 0.77 | **0.43** / **0.63** |
| matches ending all dry (↓) | 0.25 / 0.88 | 1.00 / 1.00 | 0.25 / 0.88 | **0.00** / **0.00** | **0.00** / 0.50 | 0.38 / 0.75 | **0.00** / 0.12 |
| hit / shell (↑) | 0.07 / 0.21 | 0.01 / 0.07 | 0.02 / 0.19 | 0.06 / 0.24 | 0.07 / 0.22 | 0.05 / 0.21 | **0.14** / **0.25** |
| kills / tank (↑) | 0.05 / 0.18 | 0.01 / 0.04 | 0.02 / 0.17 | 0.03 / **0.27** | 0.05 / 0.18 | 0.02 / 0.22 | **0.13** / 0.23 |
| armed gun < −5° (↓) | 0.10 / 0.07 | **0.05** / **0.05** | 0.31 / 0.24 | 0.17 / 0.06 | 0.68 / 0.43 | 0.41 / 0.25 | 0.19 / 0.14 |
| turret commands in one direction | 0.54 / 0.54 | 0.66 / 0.61 | 0.65 / 0.64 | 0.53 / 0.53 | 0.67 / 0.62 | 0.72 / 0.66 | 0.56 / 0.55 |
| turret \|command\|, median | 0.12 / 0.17 | 0.18 / 0.17 | 0.18 / 0.18 | 0.10 / 0.14 | 0.19 / 0.23 | 0.39 / 0.31 | 0.08 / 0.12 |

## Reading

- Decision rule: 570 s5 dry at 10 s 0.61 / 0.61, inside the « learned later » band. 570 emptied
  its reserve at 135 k as 580 did (gap 0.11 / 0.04, under the sd of both) and less than 579
  (0.17 / 0.18, beyond both sds); it learned to keep it between 135 k and 243 k:
  0.61 → 0.39 → 0.20 (side 1000), 0.61 → 0.48 → 0.37 (side 500).
- 579 follows the same fall to 189 k (0.30 / 0.47 against 0.39 / 0.48, under the sd): on the
  reserve, nothing separates 570 from 570 + potential in the reward + liquid-state restart
  through 189 k. 579 stops at 200 k.
- 580 falls less: 0.56 / 0.63 at 189 k (above 570 by 0.17 / 0.15; beyond both sds at side 500
  only), 0.53 / 0.58 at 297 k against 570's 0.20 / 0.37 at 243 k. The one difference left where
  the reserve readings part is 579 → 580: the episode end when no shell can reach a tank, or the
  seed. One seed per run.
- Every run of the lineage empties its reserve at 135 k (570 0.61, 579 0.78, 580 0.72, 582 and
  588 1.00 at side 1000). The curriculum runs then fall; 588 stays at 1.00 at 216 k and 297 k.
- What does separate 570 from 579 and 580 at equal steps, beyond the sds at both saves and both
  sides: the turret. 570 turns it both ways (0.53–0.54 of the commands in one direction against
  0.61–0.72) and slower at s7 (0.10 / 0.14 against 0.19–0.39); 580 at both saves and 579 at s7
  hold the armed gun low (0.24–0.68 under −5° against 0.06–0.17).

## Prediction, labels

- 570 s5 and s7 in the game: a reserve gone early, worse than s9 on « reste dangereux ».
- No label on these saves; the reading leaves the ranking of the labelled checkpoints as it was.
