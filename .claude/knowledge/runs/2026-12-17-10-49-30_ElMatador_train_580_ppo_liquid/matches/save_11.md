# Run 580, save_11 — game match vs 580 save_5, save_7 and 570 save_36

| | |
|---|---|
| save | save_11 (≈ 297 k), frontier bin 1; CSV hit 0.38, kill/ep 19, Hc −0.93, skip 0.20 at 288–312 k |
| binary | `build/arenai_agent/arenai_agent_match` built at `6c06b0fd` (= run commit `66e9a1a0` on code) |
| sides, matches | 1000 and 500, 8 matches each, seeds 0–7, GPU shared with training 580 |
| exports | `outputs/train_580_ppo_liquid/matches/save_11_side{1000,500}_*` |
| requested by | the developer (« lance la sonde ou le match si nécessaire ») |

## Table (mean ± sd over 8 matches; side 1000 / side 500)

| criterion | 580 s11 | 580 s7 | 580 s5 | 570 s36 |
|---|---|---|---|---|
| alive dry at 10 s (↓) | 0.53 / 0.58 | 0.56 / 0.63 | 0.72 / 0.65 | **0.12** / **0.17** |
| alive dry at 30 s (↓) | 0.73 / 0.72 | 0.72 / 0.77 | 0.80 / 0.79 | **0.40** / **0.51** |
| matches ending all dry (↓) | 0.62 / 0.88 | 0.38 / 0.75 | 0.25 / 0.88 | **0.00** / **0.38** |
| armed within 5° of a target (↑) | 0.08 / 0.17 | 0.14 / 0.27 | 0.18 / **0.28** | **0.29** / 0.25 |
| hit / shell (↑) | 0.07 / 0.25 | 0.05 / 0.21 | 0.02 / 0.19 | **0.14** / **0.33** |
| kills / tank (↑) | 0.06 / 0.30 | 0.02 / 0.22 | 0.02 / 0.17 | **0.07** / **0.42** |
| player killed (↑) | **0.25** / 0.38 | 0.00 / 0.12 | 0.00 / 0.38 | **0.25** / **0.75** |
| gun elevation armed, median (°) | −19.0 / −20.2 | −3.8 / −1.7 | −2.8 / −1.1 | −1.5 / −1.0 |
| armed gun < −5° (↓) | 0.74 / 0.64 | 0.41 / 0.25 | 0.31 / 0.24 | **0.14** / **0.12** |
| sweep one-direction share | 0.74 / 0.70 | 0.72 / 0.66 | 0.65 / 0.64 | 0.54 / 0.54 |
| turret \|command\| median | 0.45 / 0.37 | 0.39 / 0.31 | 0.18 / 0.18 | 0.13 / 0.15 |

## Reading

- Still worse than 570 s36 beyond sd on « reste dangereux » (alive dry at 10 s 0.53 / 0.58 vs
  0.12 / 0.17), on « trouve » (armed within 5° 0.08 / 0.17 vs 0.29 / 0.25) and on hit/shell.
- New at s11: the gun is held at about −20° when armed (median −19.0 / −20.2°, 74 % / 64 % of
  armed time below −5°), vs −4 / −2° at s7. Coincides with Hc −0.93 and skip 0.20 in the CSV.
- Combat at side 500 creeps up over s5 → s7 → s11 (kills / tank 0.17 → 0.22 → 0.30, hit/shell
  0.19 → 0.21 → 0.25), each step within sd, still below s36 (0.42, 0.33).
- Trajectory over 3 saves (s5, s7, s11): dry at 10 s flat at 0.5–0.7; turret faster and more
  one-way at each save; gun lower at s11. The CSV gain does not carry to the game.

## Prediction and labels

Prediction: enemies harmless after a few seconds, turret spinning, gun pointed at the ground.
No game label on run 580.
