# Run 580, save_5 — game match vs 570 save_36 and 570 save_9

| | |
|---|---|
| save | save_5 (≈ 135 k), frontier bin 1 (opened at 95 k) |
| binary | `build/arenai_agent/arenai_agent_match` rebuilt at `6c06b0fd` (= run commit `66e9a1a0` on code) |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 580 |
| references | 570 save_36 (≈ 985 k, best by game match), 570 save_9 (≈ 243 k, bin 1) |
| exports | `outputs/train_580_ppo_liquid/matches/save_5_side{1000,500}_*` |
| requested by | the developer (« lance un match sur la dernière save ») |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 580 s5 | 570 s36 | 570 s9 |
|---|---|---|---|
| alive dry at 10 s (↓) | 0.72 / 0.65 | **0.12** / **0.17** | 0.20 / 0.37 |
| alive dry at 30 s (↓) | 0.80 / 0.79 | **0.40** / **0.51** | 0.43 / 0.63 |
| armed at end / tanks (↑) | 0.09 / 0.01 | **0.23** / **0.08** | **0.23** / 0.07 |
| matches ending all dry (↓) | 0.25 / 0.88 | **0.00** / 0.38 | **0.00** / **0.12** |
| armed within 5° of a target (↑) | 0.18 / 0.28 | **0.29** / 0.25 | 0.22 / **0.34** |
| hit / shell (↑) | 0.02 / 0.19 | **0.14** / **0.33** | **0.14** / 0.25 |
| hits / tank (↑) | 0.27 / 3.16 | 1.52 / **7.27** | **1.67** / 4.68 |
| kills / tank (↑) | 0.02 / 0.17 | 0.07 / **0.42** | **0.13** / 0.23 |
| shells / tank | 9.88 / 15.84 | 10.45 / 21.64 | 11.50 / 18.01 |
| player impacts (↑) | 0.38 / 5.88 | 5.88 / **14.12** | **8.12** / 8.88 |
| player killed (↑) | 0.00 / 0.38 | 0.25 / **0.75** | **0.50** / 0.50 |
| armed gun < −5° (↓) | 0.31 / 0.24 | **0.14** / **0.12** | 0.19 / 0.14 |
| sweep one-direction share | 0.65 / 0.64 | 0.54 / 0.54 | 0.56 / 0.55 |

## Reading

- Worse than both references on every criterion, beyond sd, at both sides. Worst: « reste
  dangereux » — 72 % (side 1000) and 65 % (side 500) of living tanks are dry at 10 s, vs 12 % /
  17 % for 570 s36; 7 of 8 side-500 matches end all dry (mean 112 s vs 273 s).
- Fewer shells fired per tank than 570 s36, yet dry much earlier: the reserve is emptied in the
  first seconds, mostly wasted (hit/shell 0.02 at side 1000).
- Gun held low when armed (< −5°: 0.31 / 0.24, about twice s36) and a one-way turret sweep (0.65
  vs 0.54).
- Not at equal stage: 580 s5 ≈ 135 k against 570 s9 ≈ 243 k (no match of 570 at ≈ 135 k).
  One save only: a run is judged on ≥ 3 saves.
- Lead, not a cause (to go through `rl-hypothesis`): the CSV `hit` / `kill` gain of 580 over 570
  does not carry to the game; the early dump is invisible in the CSV.

## Prediction and labels

Prediction: the developer would find the enemies harmless after a few seconds (« à sec » almost
at once). No game label on run 580; the labels check of the reference ranking holds
(archivist, 2026-12-17).
