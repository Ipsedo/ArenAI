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

## Side of the nearest enemy read from the panorama encoding (2026-12-15, 23:18–23:27)

| | |
|---|---|
| binary | `build/arenai_agent/arenai_agent_probe` built 2026-12-14 18:28, called directly (`probe_checkpoint.py` has no feature option) |
| setup | side 500, 8 episodes, 32 tanks, sampled, economy 10 / 2 / 30, CUDA, GPU free, `--features --panorama_features` |
| exports | `save_41_side500_feat` (203 046 decisions, 275 s), `save_0_side500_feat` (51 136 decisions, 50 s) |
| readout | `.claude/skills/rl-hypothesis/scripts/panorama_bearing_decoding.py`: AUC of a linear decoder, left / right of the nearest living enemy 30–150° off the gun, folds by tank-episode, 6 000 rows per class; 4 min |
| asked | launch gate, plan `2026-12-15_run-575-game-roots` step 1 (T1) |

Written before the reading (the developer's choice at the gate, « Référence = non entraîné »): 0.63–0.76 under
100 m and 0.10–0.15 above `save_0` ⟹ 575 reads the side as 570 s36 and 573 s16; at `save_0` ⟹ training taught the
encoder nothing of the side; above 0.78 ⟹ better than the lineage. No ceiling: the dense bench's 0.93 is a detection
AUC (567 s32), not this label.

| band | 575 s41 (n) | 575 save_0 (n) | s41 − save_0 | 570 s36 | 573 s16 | s41 head inputs | s41 main view | s41 shuffled |
|---|---|---|---|---|---|---|---|---|
| 0–60 m | 0.784 (14 601) | 0.533 (13 951) | +0.251 | 0.761 | 0.725 | 0.640 | 0.617 | 0.494 |
| 60–100 m | 0.649 (30 419) | 0.616 (21 173) | +0.033 | 0.668 | 0.625 | 0.530 | 0.509 | 0.496 |
| 100–200 m | 0.462 (44 200) | 0.424 (811) | — | 0.550 | 0.580 | 0.529 | 0.532 | 0.517 |

- Under 60 m 575 s41 reads the side as the lineage does (0.784; 570 s36 0.761, 0.782 with the Adam decoder), 0.25
  above its own `save_0`. The 0.004 over the 0.78 bound is not read: the untrained reference itself moves by
  0.07–0.08 between runs (575 `save_0` 0.533 / 0.616, 570 `save_0` 0.616 / 0.551).
- At 60–100 m 0.649 is inside the lineage (0.625–0.668) and 0.03 above `save_0`, under that 0.07–0.08: training
  adds nothing measurable to the side reading there.
- Beyond 100 m not read: 0.462 is under the shuffled control, the script's decoder under-fits this band
  (570 `save_36_far.md`), and `save_0` has 811 rows.
- What reaches the heads holds less than the encoding: 0.640 / 0.530. The main-view encoding reads 0.617 under 60 m
  (570 s36: 0.48–0.52): not explained.
- Scope: train rules, 32 tanks, side 500 (never trained: frontier bin 1, sides ≤ 370), sampled, one seed, no fold sd
  printed. « The root of the flank is downstream of vision » is not concluded: the side label has no measured
  ceiling.
