# Run 575, save_9 — off-axis turn against the virtual shell's floor (side 500), with save_0 as control

| | |
|---|---|
| save | save_9, index ≈ 243 k, frontier bin 0 only (side ≈ 290 trained; side 500 never seen) |
| binary | `build/arenai_agent/arenai_agent_probe` built 2026-12-14 18:28 (dated `7ce5c712`, pays the run's reward, see `save_2.md`); `--force` |
| setup | side 500, 32 episodes (save_0: 8), 32 tanks, sampled actions, economy 10 / 2 / 30, CUDA, GPU shared with training 575; save_0 03:26–03:28, save_9 03:28–03:36 (2026-12-15) |
| asked | by the developer: « fais le sur la save zéro et sur la dernière »; no 574 probe at equal save |

## Question, prediction, instrument

Does the gun turn toward an enemy far off its axis, where the virtual shell $w R(m)$ is flat? Written before the
reading (`save_2.md`): if the flat zone limits the turn, the turn shows on the slope only; if not, it shows on the
floor too. Instrument and definitions: `.claude/skills/probe-checkpoint/scripts/off_axis_turn.py` (floor = $w R(m)$
of the previous decision < −0.9e-3; rows step ≥ 10, nearest enemy < 150 m, armed and dry together; command toward
the nearest by distance; per-episode mean ± se).

Known answer, save_0 (untrained): commanded rotation toward the nearest 0.000 ± 0.000 °/decision in every cell;
met. Its share-of-decisions and correlation columns wander by ± 0.1 on a mean command of 2e-3: not read.

## Commanded rotation toward the nearest (°/decision, max 18; ↑)

| \|yaw\| of the nearest | save_9 floor | save_9 slope | save_2 floor | save_2 slope |
|---|---|---|---|---|
| 0–5° | 0.512 ± 0.099 | 0.515 ± 0.030 | 0.045 ± 0.037 | 0.039 ± 0.008 |
| 5–22.5° | 0.413 ± 0.088 | **1.377** ± 0.072 | 0.122 ± 0.025 | 0.113 ± 0.018 |
| 22.5–45° | 0.282 ± 0.057 | **0.467** ± 0.101 | 0.121 ± 0.038 | 0.077 ± 0.035 |
| 45–90° | 0.182 ± 0.038 | **0.200** ± 0.060 | 0.073 ± 0.041 | 0.036 ± 0.026 |
| 90–180° | **0.084** ± 0.021 | 0.007 ± 0.035 | 0.021 ± 0.018 | 0.022 ± 0.022 |
| beyond 22.5°, pooled | **0.131** ± 0.021 | 0.117 ± 0.038 | 0.040 ± 0.015 | 0.035 ± 0.012 |

- Beyond 22.5°, floor − slope paired per episode: +0.014 ± 0.039 at save_9 (+0.006 ± 0.016 at save_2).
- Beyond 22.5°, share of decisions whose mean command reduces \|yaw\|: 0.506 ± 0.003 floor, 0.505 ± 0.004 slope;
  corr(tanh μ canon_x, sign yaw) −0.003 ± 0.012 / −0.006 ± 0.008. Within 22.5° on the slope: 0.62–0.66 and
  −0.32 / −0.35. Mean μ canon_x +0.098 (a standing turn to one side).
- Floor: share of decisions 0.455 ± 0.011 (save_2 0.408, save_0 0.556); floor at t ⟹ off the floor at t + 1 s
  0.175 ± 0.006 (save_2 0.167, save_0 0.088, +11 se); ⟹ $w R(m)$ > 0 at t + 3 s 0.070 ± 0.004 (0.041, 0.004, +15 se).

## Marker at equal index, existing exports (no floor split: their binary pays no virtual shell)

Same command reading on 574 save_9 (243 k, side 500, 8 episodes, binary `bae7df27`):

| \|yaw\| of the nearest | 575 s9 | 574 s9 | (575 − 574) / se |
|---|---|---|---|
| 0–5° | 0.510 ± 0.028 | 0.549 ± 0.057 | −0.6 |
| 5–22.5° | **1.142** ± 0.067 | 0.570 ± 0.141 | +3.7 |
| 22.5–45° | **0.320** ± 0.050 | 0.205 ± 0.057 | +1.5 |
| 45–90° | **0.162** ± 0.030 | 0.079 ± 0.032 | +1.9 |
| 90–180° | **0.050** ± 0.019 | 0.004 ± 0.021 | +1.6 |
| beyond 22.5°, pooled | **0.115** ± 0.019 | 0.046 ± 0.022 | +2.4 |

On record under the pre-bell reward, another definition (571 M41, filters not stated): save_10 0.50 / 0.34 / 0.36 /
0.17 and save_48 0.24 / 0.15 / 0.10 / 0.11 at 30–40 / 40–60 / 60–90 / 90–150°.

## Standard readings (side 500, sampled; save_2 in brackets)

- Reserve: emptied by 10 s 0.679 ± 0.077 (0.980), by 30 s 0.836 (0.996); first empty median 5.7 s (3.1); dry
  among the living at 10 s 0.762 (0.981).
- Shooting: hit / shell 0.233 ± 0.035 (0.053); by best-target distance 0.57 / 0.41 / 0.14 / 0.09 / 0.09 at
  0–60 / 60–100 / 100–150 / 150–250 / ≥ 250 m; median angle at fire 2.5° / 2.7° under 100 m.
- Trigger: armed p_fire ≥ 20° off axis 0.186 ± 0.032 (0.442), within 5° angle only 0.458; the aligned-and-close
  cell holds 194 decisions, under the 300 floor.
- Turret within 5° of a target 0.424 (0.402).

## Conclusions

- Refuted at save_9 (and not met at save_2): « the flat zone of the virtual shell limits the turn ». Beyond the
  zoomed field the gun is commanded toward the nearest enemy as much on the floor as on the slope
  (+0.014 ± 0.039), the floor cell itself +6.2 se above the untrained save.
- Established: that turn is weak and blind to the enemy's side: 0.13 °/decision (1.3 °/s) of 18, decreasing
  with the angle, 0.506 of decisions on the right side. Side reading exists inside the zoomed field only.
- Established: the gun leaves the floor within 1 s twice as often as untrained (0.175 vs 0.088).
- Within noise: 575 above 574 at equal index beyond 22.5° (+2.4 se pooled, one export each, 8 episodes for 574);
  established inside the field (5–22.5°: +3.7 se).
- Scope: train rules, side never trained, one seed; floor exits include enemy and chassis motion; the nearest by
  distance is not the reward's best-laid enemy in sight; 575 vs 574 carries three changes (G5 imposed); no game
  match.
- Next: the game match planned at the save nearest 297 k vs 574 save_11 (protocol of 2026-12-14).
