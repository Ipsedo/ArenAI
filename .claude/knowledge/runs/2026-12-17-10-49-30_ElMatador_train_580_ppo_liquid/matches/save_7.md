# Run 580, save_7 — game match vs 580 save_5 and 570 save_36

| | |
|---|---|
| save | save_7 (≈ 189 k), frontier bin 1; CSV hit 0.36, kill/ep 17 at 180–192 k |
| binary | `build/arenai_agent/arenai_agent_match` built at `6c06b0fd` (= run commit `66e9a1a0` on code) |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 580 |
| exports | `outputs/train_580_ppo_liquid/matches/save_7_side{1000,500}_*` |
| requested by | the developer (« lance un match sur la dernière save ») |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 580 s7 | 580 s5 | 570 s36 |
|---|---|---|---|
| alive dry at 10 s (↓) | 0.56 / 0.63 | 0.72 / 0.65 | **0.12** / **0.17** |
| alive dry at 30 s (↓) | 0.72 / 0.77 | 0.80 / 0.79 | **0.40** / **0.51** |
| armed at end / tanks (↑) | 0.05 / 0.02 | 0.09 / 0.01 | **0.23** / **0.08** |
| matches ending all dry (↓) | 0.38 / 0.75 | 0.25 / 0.88 | **0.00** / **0.38** |
| armed within 5° of a target (↑) | 0.14 / 0.27 | 0.18 / **0.28** | **0.29** / 0.25 |
| hit / shell (↑) | 0.05 / 0.21 | 0.02 / 0.19 | **0.14** / **0.33** |
| hits / tank (↑) | 0.66 / 3.67 | 0.27 / 3.16 | **1.52** / **7.27** |
| kills / tank (↑) | 0.02 / 0.22 | 0.02 / 0.17 | **0.07** / **0.42** |
| player impacts (↑) | 0.00 / 4.00 | 0.38 / 5.88 | **5.88** / **14.12** |
| player killed (↑) | 0.00 / 0.12 | 0.00 / 0.38 | **0.25** / **0.75** |
| armed gun < −5° (↓) | 0.41 / 0.25 | 0.31 / 0.24 | **0.14** / **0.12** |
| sweep one-direction share | 0.72 / 0.66 | 0.65 / 0.64 | 0.54 / 0.54 |
| turret \|command\| median | 0.39 / 0.31 | 0.18 / 0.18 | 0.13 / 0.15 |

## Reading

- Still worse than 570 s36 on every criterion, beyond sd, at both sides; worst on « reste
  dangereux » (alive dry at 10 s 0.56 / 0.63 vs 0.12 / 0.17).
- s7 vs s5: within sd on every criterion except the turret: median |command| doubles (0.39 / 0.31
  vs 0.18 / 0.18) and the sweep is more one-way at side 1000 (0.72 vs 0.65). The gun is held low
  more often at side 1000 (0.41 vs 0.31, within sd).
- The CSV gain from 135 k to 189 k (hit 0.30 → 0.36, kill/ep 12 → 17) does not carry to the game.
- Trajectory: 2 saves played (s5, s7); a run is judged on ≥ 3.

## Prediction and labels

Prediction: enemies harmless after a few seconds, turret spinning one way. No game label on
run 580.
