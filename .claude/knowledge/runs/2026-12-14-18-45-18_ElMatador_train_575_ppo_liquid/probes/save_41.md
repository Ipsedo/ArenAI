# Run 575, save_41 — deterministic probe (side 500): the sampled probe against the game's turret

| | |
|---|---|
| save | save_41, index ≈ 1.107 M, frontier bin 1 (side 500 never trained) |
| binary | `build/arenai_agent/arenai_agent_probe` built 2026-12-14 18:28 (pays the run's reward, `save_2.md`); `--force` |
| setup | side 500, 8 episodes, 32 tanks, `--deterministic`, economy 10 / 2 / 30, CUDA, GPU free; 2026-12-15 21:21–21:25 |
| asked | launch gate: does sampling inflate the turret's motion against the game's deterministic play |

Summary line: hit / shell 0.390, first empty reserve 10.7 s, emptied 0.512, disarmed 0.343, turret < 5° 0.354,
p_fire aligned and close 0.745 (n 18) / off axis 0.022, shots fired within 5° 0.778 (hit / shell 0.483); hit / shell
0.73 / 0.55 / 0.35 / 0.22 / 0.14 at 0–60 / 60–100 / 100–150 / 150–250 / ≥ 250 m (save_15, sampled: 0.66 / 0.43 /
0.13 / 0.11 / 0.12), median angle at fire 1.9° at 60–150 m (save_15: 2.4° / 5.5°).

## Turret joystick with the nearest enemy off the gun by ≥ 45°, under 150 m

`.claude/skills/probe-checkpoint/scripts/flank_turn_probe.py`, joystick = $\tanh(\mu)^3$ of the mean action;
`.claude/skills/game-match/scripts/flank_turn.py` for the game column. Written before the reading: if sampling
inflates the motion, the deterministic probe's median falls toward 0.02 (sampled saves 11 / 15: 0.06); otherwise it
stays at 0.06.

| checkpoint | sampled probe | deterministic probe | game match (side 500) |
|---|---|---|---|
| 575 s41 | — | 0.023 (episode mean 0.033 ± 0.024 sd) | 0.015 (match mean 0.020 ± 0.016 sd) |
| 575 s15 | 0.067 (0.070 ± 0.021) | — | 0.022 |
| 575 s11 | 0.056 | — | 0.008 |
| 571 s48 | 0.062 | 0.024 | 0.016 |
| 570 s36 (linear command) | 0.208 | 0.184 | 0.154 |

- Prediction met on 575 (0.023), with the save confounded (no sampled probe of save_41); established at equal save
  on 571 save_48 (0.062 → 0.024, game 0.016). With the cubic command the sampled probe shows 2.5–3 times the turret
  command the game plays; the mean follows the previous sampled action (corr 0.53–0.55 at saves 11 / 15). 570
  save_36, linear command, reads alike in the three (0.21 / 0.18 / 0.15).
- Toward / away under 60 m, deterministic: 0.219 ± 0.029 / 0.209 ± 0.033 (se over episodes); save_0: 0.000 / 0.000.
  Side-blind, as in the game (`../matches/save_41.md`).
- Scope: train rules, 32 tanks, one seed, 8 episodes; reward changes of 575 confounded (G5 imposed).
