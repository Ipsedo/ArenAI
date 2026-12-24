# Run 590, save_8 — game match against 588 at 216 k (2026-12-24)

| | |
|---|---|
| save | save_8 (≈ 216 k), training sides drawn in 250–445 m, guns born laid |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-24 at `f0d9c273`; the run's commit `a6ebaf68` adds archive notes only |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 590 |
| exports | `outputs/train_590_ppo_liquid/matches/save_8_side{1000,500}_*` |
| question, decision rule | those of [save_5](save_5.md): under 0.80 by 297 k ⟹ the training sides; 0.95 or more ⟹ the born-laid guns |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 590 s8 (216 k) | 590 s5 (135 k) | 588 s8 (216 k) | 580 s7 (189 k) | 580 s11 (297 k) |
|---|---|---|---|---|---|
| alive dry at 10 s (↓) | 1.00 ± 0.00 / 0.99 ± 0.03 | 1.00 ± 0.00 / 0.99 ± 0.03 | 1.00 ± 0.00 / 1.00 ± 0.00 | 0.56 ± 0.19 / 0.63 ± 0.12 | **0.53 ± 0.10** / **0.58 ± 0.18** |
| matches ending all dry (↓) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | **0.38** / **0.75** | 0.62 / 0.88 |
| match length (s) | 19 / 18 | 16 / 16 | 15 / 17 | 254 / 144 | 193 / 154 |
| armed with the gun under 5° of a target (↑) | 0.22 / 0.38 | 0.21 / 0.35 | **0.24** / **0.40** | 0.14 / 0.27 | 0.08 / 0.17 |
| hit / shell (↑) | 0.01 / 0.12 | 0.01 / 0.09 | 0.00 / 0.11 | 0.05 / 0.21 | **0.07** / **0.25** |
| kills / tank (↑) | 0.02 / 0.12 | 0.01 / 0.08 | 0.00 / 0.09 | 0.02 / 0.22 | **0.06** / **0.30** |
| tanks without a hit (↓) | 0.99 / 0.78 | 0.98 / 0.81 | 0.98 / 0.83 | 0.94 / 0.66 | **0.90** / **0.46** |
| armed gun < −5° (↓) | 0.10 / 0.09 | 0.12 / 0.08 | **0.05** / **0.06** | 0.41 / 0.25 | 0.74 / 0.64 |
| turret commands in one direction | 0.62 / 0.59 | 0.60 / 0.59 | 0.68 / 0.63 | 0.72 / 0.66 | 0.74 / 0.70 |
| turret \|command\|, median | 0.14 / 0.13 | 0.11 / 0.14 | 0.05 / 0.05 | 0.39 / 0.31 | 0.45 / 0.37 |

## Reading

- Nothing moved since save_5: every living tank dry at 10 s (1.00 / 0.99), every match over all dry in 8–22 s,
  as 588 at the same step count. 580 stood at 0.56 / 0.63 at 189 k.
- Rule at save_8: in the « born-laid guns » band; read at 297 k (save_11 to play).
- Training at 210–225 k: `ep` 14.4 s (12.0 at 135–150 k; 580 23.1 s at 210–225 k, 588 10.1 s), hit per shell 0.35,
  2.0 shots per second.
- The match's hit per shell stays at 588's level (0.01 / 0.12 against 0.00 / 0.11): the guard as written is not
  met, see [save_5](save_5.md).

## Prediction, labels

- 590 save_8 in the game: the reserve gone in the first seconds, as 588.
- No label on this save; the reading leaves the ranking of the labelled checkpoints as it was.
