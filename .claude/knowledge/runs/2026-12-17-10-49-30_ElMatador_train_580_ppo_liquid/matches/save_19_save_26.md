# Run 580, save_19 and save_26 — game match against 570 at the same step counts (2026-12-24)

| | |
|---|---|
| saves | save_19 (≈ 513 k; bins 0–2 open, mean training side 392 m), save_26 (≈ 702 k, the run's last; mean side 423 m) |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-24 at `f0d9c273`; run → binary on the game side: one shell economy per tank (the game's for all), the fire rank of a landed shell, `--hold_fire_seconds` and `--fire_under` at 0 — no effect on a match |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with a probe |
| exports | `outputs/train_580_ppo_liquid/matches/save_{19,26}_side{1000,500}_*` |
| question | does 580 end up keeping its shells as 570 did, or does it stay at 0.5–0.6 of its living tanks dry at 10 s? |
| decision rule (written before) | later only ⟹ 580 at 513 k joins 570 s19 (0.24 / 0.31); a lasting gap ⟹ 580 stays at 0.5–0.6 |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 580 s11 (297 k) | 580 s19 (513 k) | 580 s26 (702 k) | 570 s9 (243 k) | 570 s19 (513 k) | 570 s36 (985 k) |
|---|---|---|---|---|---|---|
| alive dry at 10 s (↓) | 0.53 ± 0.10 / 0.58 ± 0.18 | 0.40 ± 0.14 / 0.42 ± 0.17 | 0.26 ± 0.08 / 0.30 ± 0.12 | 0.20 ± 0.09 / 0.37 ± 0.14 | 0.24 ± 0.10 / 0.31 ± 0.09 | **0.12 ± 0.09** / **0.17 ± 0.12** |
| alive dry at 30 s (↓) | 0.73 / 0.72 | 0.54 / 0.60 | 0.44 / 0.57 | 0.43 / 0.63 | 0.43 / 0.61 | **0.40** / **0.51** |
| alive dry at 120 s (↓) | 0.90 / 0.88 | 0.63 / **0.64** | **0.57** / 0.72 | 0.64 / 0.80 | 0.67 / 0.71 | 0.63 / 0.71 |
| matches ending all dry (↓) | 0.62 / 0.88 | **0.00** / **0.00** | **0.00** / 0.25 | **0.00** / 0.12 | 0.12 / 0.12 | **0.00** / 0.38 |
| armed with the gun under 5° of a target (↑) | 0.08 / 0.17 | 0.18 / 0.21 | 0.17 / 0.18 | 0.22 / **0.34** | 0.24 / 0.33 | **0.29** / 0.25 |
| hit / shell (↑) | 0.07 / 0.25 | 0.10 / **0.35** | 0.12 / 0.34 | **0.14** / 0.25 | 0.11 / 0.32 | **0.14** / 0.33 |
| kills / tank (↑) | 0.06 / 0.30 | 0.05 / 0.40 | 0.08 / 0.39 | **0.13** / 0.23 | 0.09 / 0.39 | 0.07 / **0.42** |
| tanks without a hit (↓) | 0.90 / 0.46 | 0.86 / 0.38 | 0.88 / 0.36 | **0.82** / 0.48 | 0.84 / **0.34** | **0.82** / **0.34** |
| armed gun < −5° (↓) | 0.74 / 0.64 | 0.18 / 0.15 | 0.19 / 0.17 | 0.19 / 0.14 | 0.20 / **0.12** | **0.14** / **0.12** |
| turret commands in one direction | 0.74 / 0.70 | 0.80 / 0.71 | 0.81 / 0.72 | 0.56 / 0.55 | 0.55 / 0.55 | 0.54 / 0.54 |
| turret \|command\|, median | 0.45 / 0.37 | 0.58 / 0.47 | 0.60 / 0.46 | 0.08 / 0.12 | 0.11 / 0.13 | 0.13 / 0.15 |

## Reading

- Worse than 570 first. At 513 k, side 1000, 580 has more living tanks dry at 10 s (0.40 against
  0.24, beyond both sds by 0.02); side 500 within the sd (0.42 against 0.31). The turret sweeps
  one way and fast at every save (0.71–0.81 of the commands in one direction against 0.54–0.56,
  median command 0.46–0.60 against 0.11–0.15, many sds), and the armed gun is less often under
  5° of a target (0.17–0.21 against 0.24–0.33 at 513 k, within the sd at side 1000).
- Decision rule: neither branch as written. 580 does not stay at 0.5–0.6: it keeps falling,
  0.72 → 0.56 → 0.53 → 0.40 → 0.26 (side 1000), 0.65 → 0.63 → 0.58 → 0.42 → 0.30 (side 500),
  and at 702 k stands where 570 stood at 513 k (0.24 / 0.31). 580 learns to keep its reserve,
  later than 570: no lasting gap between 570 and 580 on the reserve.
- Past 10 s the two runs are level from 513 k on: dry at 30 s and 120 s, matches ending all dry,
  hit per shell, kills, tanks without a hit, the low gun (gone at 513 k: 0.18 / 0.15 against
  0.74 / 0.64 at 297 k).
- What lasts between 570 and 580 is the one-way fast sweep, present in 579 from 135 k
  (`../../2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/matches/save_5_save_7.md`).
- The reserve emptied at 10 s by every living tank is 582's and 588's alone: 588 1.00 at 135 k,
  216 k and 297 k, against 580's 0.72 → 0.53 over the same steps. One seed per run.

## Prediction, labels

- 580 s26 in the game: keeps its reserve about as 570 s19, sweeps the turret without stopping.
- No label on these saves; the reading leaves the ranking of the labelled checkpoints as it was.
