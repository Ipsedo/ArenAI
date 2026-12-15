# Run 575, save_41 — game match, the save the developer played (side 1000, 16 tanks)

| | |
|---|---|
| save | save_41, index ≈ 1.107 M, frontier bin 1 (sides 290–370 trained, 32 tanks; no bin 2); markers 575 saves 15 / 20, 574 save_20, 570 save_36 (their exports) |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-14 18:28 (inference diff vs the run = reward only) |
| setup | game rules, deterministic agent, 16 tanks + idle player, sides 500 and 1000, 8 matches each, seeds 0–7, GPU free; 2026-12-15 21:05–21:21 |
| asked | launch gate, after the developer's verdict of 2026-12-15 on this save (`game_labels.md`), given before any match of it |

Written before the launch: if the train turn of ≈ 690 k (`analysis.md`) reached the game, living tanks dry at 30 s
fall under 0.28 at side 500 (save_20: 0.42); otherwise the reading of save_20.

Mean ± sd over matches.

| side 1000 (the developer's setting) | 575 s41 | 575 s20 | 575 s15 | 574 s20 | 570 s36 |
|---|---|---|---|---|---|
| armed time within 5° of a target ↑ | 0.15 ± 0.06 | 0.06 ± 0.04 | 0.09 ± 0.04 | 0.19 ± 0.07 | **0.29** ± 0.07 |
| living tanks dry at 10 s ↓ | 0.35 ± 0.05 | 0.20 ± 0.11 | 0.25 ± 0.08 | **0.01** ± 0.02 | 0.12 ± 0.09 |
| living tanks dry at 30 s ↓ | 0.50 ± 0.08 | 0.36 ± 0.13 | 0.39 ± 0.12 | **0.01** ± 0.02 | 0.40 ± 0.10 |
| armed tanks at the end / tanks ↑ | 0.18 ± 0.11 | 0.33 ± 0.10 | 0.22 ± 0.13 | **0.83** ± 0.07 | 0.23 ± 0.12 |
| matches with the idle player hit ↑ | 1 / 8 | 1 / 8 | 1 / 8 | 0 / 8 | **4** / 8 |
| hits / tank ↑ | 0.99 ± 1.27 | 0.30 ± 0.43 | 0.66 ± 0.77 | 0.86 ± 0.54 | **1.52** ± 0.81 |
| kills / tank ↑ | 0.07 ± 0.09 | 0.02 ± 0.03 | 0.05 ± 0.05 | **0.08** ± 0.04 | 0.07 ± 0.07 |
| hit / shell ↑ | 0.08 ± 0.09 | 0.04 ± 0.05 | 0.06 ± 0.07 | **0.30** ± 0.19 | 0.14 ± 0.05 |
| tanks without a hit ↓ | 0.91 ± 0.12 | 0.98 ± 0.03 | 0.95 ± 0.05 | 0.90 ± 0.05 | **0.82** ± 0.08 |
| shots with the gun line 32 m or more from any enemy ↓ | 0.74 ± 0.16 | 0.79 ± 0.06 | | | **0.58** ± 0.11 |
| shots fired in the first 10 s ↓ | 0.53 | 0.45 | | | **0.34** |
| armed gun under −5° ↓ | 0.15 ± 0.15 | 0.55 ± 0.16 | 0.23 ± 0.17 | 0.27 ± 0.10 | **0.14** ± 0.09 |

| side 500 | 575 s41 | 575 s20 | 575 s15 | 574 s20 | 570 s36 |
|---|---|---|---|---|---|
| armed time within 5° of a target ↑ | 0.12 ± 0.04 | 0.08 ± 0.05 | 0.09 ± 0.04 | 0.21 ± 0.08 | **0.25** ± 0.12 |
| living tanks dry at 10 s ↓ | 0.30 ± 0.10 | 0.28 ± 0.10 | 0.23 ± 0.11 | **0.03** ± 0.04 | 0.17 ± 0.12 |
| living tanks dry at 30 s ↓ | 0.51 ± 0.21 | 0.42 ± 0.14 | 0.41 ± 0.13 | **0.04** ± 0.06 | 0.51 ± 0.11 |
| impacts on the idle player ↑ | 12.4 ± 8.8, killed 6 / 8 | 6.6 ± 7.5, 4 / 8 | 5.0 ± 7.0, 3 / 8 | 0 | **14.1** ± 6.7, 6 / 8 |
| hits / tank ↑ | 5.83 ± 1.57 | 3.33 ± 0.69 | 3.82 ± 1.85 | 3.79 ± 0.52 | **7.27** ± 1.52 |
| kills / tank ↑ | **0.44** ± 0.15 | 0.27 ± 0.07 | 0.30 ± 0.13 | 0.32 ± 0.05 | 0.42 ± 0.08 |
| hit / shell ↑ | 0.31 ± 0.04 | 0.24 ± 0.04 | 0.25 ± 0.08 | **0.55** ± 0.06 | 0.33 ± 0.03 |
| armed gun under −5° ↓ | **0.09** ± 0.05 | 0.53 ± 0.17 | 0.24 ± 0.23 | 0.31 ± 0.11 | 0.12 ± 0.08 |

- **Worse than save_20 on the reserve**: side 1000, dry at 10 s 0.35 ± 0.05 vs 0.20 ± 0.11 and at 30 s 0.50 ± 0.08
  vs 0.36 ± 0.13, beyond both sds; side 500 0.51 ± 0.21 at 30 s, the pre-stated rule (under 0.28) not met. The train
  turn of 690 k (`dry` 0.71 → 0.45–0.56 in the CSV) is not in the game.
- Side 1000: nine tanks of ten never hit anything (0.91 ± 0.12), 0.07 kill and 0.08 hit per shell, the idle player
  untouched in 7 matches of 8; 0.74 of the shells leave with the gun line 32 m or more from any enemy (hit / shell
  0.01), 0.53 of them in the first 10 s. The nearest target is at a median 179 m (side 500: 128 m), under 150 m
  on 0.37 of the decisions (side 500: 0.61).
- Side 500, against save_20, beyond both sds: hits / tank 5.83 vs 3.33, kills / tank 0.44 vs 0.27, hit / shell 0.31
  vs 0.24, low gun 0.09 vs 0.53; kills / tank at 570 save_36's level (0.42). The side-500 table alone reads as
  progress; the developer's setting is the other one.

## Flank turn (`.claude/skills/game-match/scripts/flank_turn.py`)

Nearest target off the gun by 45–135°, turret joystick toward / away (|command| > 0.05), mean ± sd over matches;
spells whose gun comes within 10° in 10 s (count).

| | 575 s41 s500 | 575 s41 s1000 | 575 s20 s500 | 574 s20 s500 | 570 s36 s500 |
|---|---|---|---|---|---|
| under 60 m: toward / away | 0.19 ± 0.10 / 0.20 ± 0.11 | 0.28 ± 0.24 / 0.19 ± 0.15 | 0.14 / 0.15 | 0.03 / 0.03 | 0.42 ± 0.03 / 0.39 ± 0.06 |
| under 60 m: gun within 10° in 10 s | 0.38 (68) | 0.35 (34) | 0.55 (122) | 0.06 (81) | 0.40 (45) |
| 60–150 m: toward / away | 0.19 / 0.19 | 0.18 / 0.18 | 0.16 / 0.19 | 0.02 / 0.02 | 0.41 / 0.40 |
| idle player nearest under 60 m: time with the gun within 5° of it / off the field | 0.08 / 0.86 | 0.00 / 0.96 | 0.34 / 0.43 | 0.00 / 0.98 | 0.33 / 0.52 |

- Established: the turret command does not carry the side of a flank target, at any distance, in any of the four
  checkpoints (toward ≈ away within the sds; sign control −9.4 / +9.4 °/decision). 575 leaves the turret under 0.05
  on 0.63 (side 500) and 0.74 (side 1000) of the flank decisions; 574 save_20 on 0.96; 570 save_36 on 0.19.
- No known answer under game rules: no untrained match, no oracle export; `--acquire_oracle` gives the positive
  control when needed.

Label check: 575 save_41, side 1000, « désastreux … ne se retourne pas … vide sa réserve tout de suite … me vise …
que de près » (2026-12-15, given before this match). The side-1000 table and the flank reading agree with each
clause; the side-500 table does not predict « désastreux ». Scope: one seed; three changes confounded (G5
imposed); the label was given on another machine, one play.

## At the trained spacing: 32 tanks, side 320 (2026-12-15 22:12–22:30, GPU free, 8 matches, seeds 0–7)

Asked through the launch gate. Rivals: the emptied reserve and the shells in the void derive from the curriculum
(575 trained on sides 290–370 at 32 tanks only, frontier bin 1) or not. Written before the launch: if they do,
living tanks dry at 30 s under 0.28 and shots with the gun line 32 m or more from any enemy under 0.30; otherwise
0.51 and 0.30 or more, as at 16 tanks side 500. No reference checkpoint at these conditions: save_41 against itself.

| save_41 | 32 tanks, side 320 | 16 tanks, side 500 | 16 tanks, side 1000 |
|---|---|---|---|
| nearest target, median (m) | 68 | 128 | 179 |
| living tanks dry at 10 s ↓ | **0.24** ± 0.13 | 0.30 ± 0.10 | 0.35 ± 0.05 |
| living tanks dry at 30 s ↓ | 0.53 ± 0.19 | 0.51 ± 0.21 | **0.50** ± 0.08 |
| living tanks dry at 60 s ↓ | 0.63 ± 0.19 | 0.63 ± 0.15 | **0.60** ± 0.05 |
| shells fired per tank by 10 s / 30 s | 15.1 / 19.8 | 8.7 / 13.6 | 4.9 / 6.6 |
| shots with the gun line 32 m or more from any enemy ↓ | **0.13** ± 0.03 | 0.30 ± 0.07 | 0.74 ± 0.16 |
| hit / shell ↑ | **0.47** ± 0.03 | 0.31 ± 0.04 | 0.08 ± 0.09 |
| hits / tank ↑ | **10.49** ± 0.69 | 5.83 ± 1.57 | 0.99 ± 1.27 |
| kills / tank ↑ | **0.80** ± 0.07 | 0.44 ± 0.15 | 0.07 ± 0.09 |
| tanks without a hit ↓ | **0.28** ± 0.07 | 0.58 ± 0.08 | 0.91 ± 0.12 |
| armed time within 5° of a target ↑ | **0.25** ± 0.05 | 0.12 ± 0.04 | 0.15 ± 0.06 |
| flank target under 60 m: turret toward / away | 0.22 ± 0.08 / 0.20 ± 0.06 | 0.19 ± 0.10 / 0.20 ± 0.11 | 0.28 ± 0.24 / 0.19 ± 0.15 |

- « The emptied reserve derives from the curriculum »: **refuted**. Dry at 30 s 0.53 ± 0.19 at the trained spacing
  (rule: under 0.28), equal to 0.51 and 0.50 at the two game spacings, at 10, 30 and 60 s alike, while the shells
  fired per tank go 15.1 / 8.7 / 4.9 by 10 s (a hit gives 2 shells back).
- « The shells in the void derive from the curriculum »: rule met. 0.13 ± 0.03 of the shots leave 32 m or more
  from any enemy at the trained spacing against 0.30 and 0.74, beyond both sds; hit / shell 0.47 (train CSV at
  1.09–1.15 M: 0.446), kills / tank 0.80, tanks without a hit 0.28.
- The flank turn does not move with the spacing: toward ≈ away at the three (0.22 / 0.20 at the trained one).
- Scope: one checkpoint, one seed, no reference checkpoint at 32 tanks side 320; the idle player is one tank of 33.

## When the reserve is spent: an opening burst (`.claude/skills/game-match/scripts/opening_fire.py`)

Shells per second and per armed tank with no enemy within 22.5° of the gun, by time since the start; the
deterministic probe column is `../probes/save_41.md`'s export (train rules, 32 tanks, side 500).

| time since the start | 32 tanks, side 320 | 16 tanks, side 500 | 16 tanks, side 1000 | deterministic probe |
|---|---|---|---|---|
| 0–10 s | 0.68 | 0.49 | 0.59 | 0.45–0.81 |
| 10–30 s | 0.47 | 0.16 | 0.10 | 0.18 |
| 30–120 s | 0.12 | 0.06 | 0.03 | 0.05 |
| 120–300 s | 0.06 | 0.02 | 0.01 | 0.07 (120–180 s) |

| | 32 tanks, side 320 | 16 tanks, side 500 | 16 tanks, side 1000 |
|---|---|---|---|
| tanks firing 8 shells or more in the first 10 s | 0.71 | 0.51 | 0.36 |
| tanks firing 2 shells at most in the first 10 s | 0.16 | 0.35 | 0.47 |
| first 5 shells land a hit (share of the tanks) | 0.85 | 0.47 | 0.10 |
| ending dry, first 5 shells with / without a hit | 0.35 / 0.66 | 0.76 / 0.88 | 0.60 / 0.97 |
| opening shots (first 10 s) with no enemy in the field | 0.06 | 0.19 | 0.45 |
| opening shots at an enemy in the field, gun line 32 m or more off (median distance) | 0.02 (192 m) | 0.11 (277 m) | 0.38 (479 m) |
| armed time with the gun line in the void / shells per second there | 0.59 / 0.19 | 0.81 / 0.11 | 0.88 / 0.09 |

- Established: the reserve is spent by a burst tied to the start, not to the scene. With nothing in the gun's
  field the tank fires 0.5–0.7 shell per second in the first 10 s and 0.01–0.07 after 30 s, at the three spacings
  and under train rules alike; the tanks split into those that fire 8 shells or more in 10 s and those that fire 2
  at most.
- Established: the burst pays at the trained spacing and not at the game's. 0.85 of the tanks land a hit in their
  first 5 shells at 32 tanks side 320 (a hit gives 2 shells back), 0.10 at 16 tanks side 1000, where 0.97 of the
  others end dry; a dry tank cannot gain a shell.
- Cause of the blind fire at the start not established.
- Flank turn of armed against dry tanks (flank target under 150 m, toward / away): 0.22 / 0.20 against 0.18 / 0.18
  at side 320, 0.21 / 0.21 against 0.18 / 0.18 at side 500, 0.18 / 0.18 against 0.18 / 0.18 at side 1000: « a
  tank with shells turns toward its flank, a dry one does not » refuted.

## Against 570 save_36 at the trained spacing: 32 tanks, side 320 (2026-12-15 23:38–23:52, GPU free, 8 matches, seeds 0–7)

Asked through the launch gate (plan `2026-12-15_run-575-game-roots`). 570 save_36 (985 k, bins 0–3 open, side 320
in its bin 0; label « il l'utilise mais que de près ») played by
`outputs/train_570_ppo_liquid/match_bin/arenai_agent_match`, built 2026-12-15 23:37 at its commit `37d5f521`
(linear gun command); export `outputs/train_570_ppo_liquid/matches/save_36_n32_side320`. Written before the launch:
if the level held near is the only cause of 575's weak aim, 575 save_41 equals or exceeds 570 save_36 on hit /
shell, kills / tank and tanks without a hit, within the sds; otherwise 570 save_36 is better beyond both sds.

| 32 tanks, side 320 | 570 save_36 | 575 save_41 |
|---|---|---|
| matches ended with every living tank dry ↓ | 2 of 8 (65 s, 105 s) | **0 of 8** |
| living tanks dry at 10 s ↓ | **0.06** ± 0.05 | 0.24 ± 0.13 |
| living tanks dry at 30 s ↓ | **0.40** ± 0.11 | 0.53 ± 0.19 |
| living tanks dry at 60 s ↓ | **0.59** ± 0.22 | 0.63 ± 0.19 |
| hit / shell ↑ | **0.51** ± 0.02 | 0.47 ± 0.03 |
| hits / tank ↑ | **12.66** ± 0.69 | 10.49 ± 0.69 |
| kills / tank ↑ | **0.84** ± 0.04 | 0.80 ± 0.07 |
| tanks without a hit ↓ | **0.16** ± 0.07 | 0.28 ± 0.07 |
| shots with the gun line 32 m or more from any enemy ↓ | **0.10** ± 0.02 | 0.13 ± 0.03 |
| armed time within 5° of a target ↑ | **0.35** ± 0.10 | 0.25 ± 0.05 |
| armed time with the enemy off the field ↓ | **0.29** ± 0.08 | 0.43 ± 0.16 |
| impacts on the idle player ↑ | **25.1** ± 5.9 | 16.0 ± 7.2 |
| idle player killed ↑ | **8 of 8** | 6 of 8 |
| flank target under 60 m: turret toward / away | 0.47 ± 0.03 / 0.40 ± 0.01 | 0.22 ± 0.08 / 0.20 ± 0.06 |
| flank target under 60 m: mean command toward (°/decision) ↑ | **0.66** ± 0.31 | 0.24 ± 0.23 |
| flank target under 60 m: gun within 10° of it in 3 s / 10 s ↑ | **0.36** (n 250) / **0.58** (n 114) | 0.19 (n 333) / 0.43 (n 186) |
| no enemy in the field: shells per second at 0–10 s / 10–30 s ↓ | **0.30** / **0.38** | 0.68 / 0.47 |
| tanks firing 8 shells or more in the first 10 s | 0.71 | 0.71 |
| first 5 shells land a hit (share of the tanks) ↑ | **0.98** | 0.85 |

- Rule not met on two of its three criteria: 570 save_36 is better beyond both sds on hit / shell (0.51 against
  0.47) and tanks without a hit (0.16 against 0.28); kills / tank within the sds (0.84 against 0.80). Also beyond
  both sds: hits / tank, dry at 10 s, impacts on the player, mean flank command. 575 save_41 is under the reference
  at the spacing it trained on: the level held near is not the whole of its weak aim.
- The gap is small beside 575's own fall with the spacing (hit / shell 0.47 → 0.31 → 0.08 at 32 tanks side 320,
  16 tanks sides 500 / 1000).
- Worse for 570 save_36: two matches end with every living tank dry (65 s, 105 s), none for 575.
- Flank: under 60 m 570 save_36 brings the gun within 10° of a flank target in 3 s for 0.36 of the spells against
  0.19, with a mean command toward it of 0.66 against 0.24 °/decision, while both panorama encodings read the side
  alike under 60 m (AUC 0.76 / 0.78, `../probes/save_41.md`): the gap in the turn is not in the encoding's side
  reading. The toward / away shares are not comparable across the two (0.05 threshold on a linear against a cubic
  joystick).
- Opening: the same 0.71 of the tanks fire 8 shells or more in the first 10 s; with no enemy in the field 570
  fires 0.30 shell/s in the first 10 s against 0.68.
- Labels check: 570 save_36 « l'utilise mais que de près » and 575 save_41 « même de près il ne se retourne pas »
  are ranked as the developer did on the flank turn under 60 m.
- Scope: two checkpoints, one seed each; they differ by the gun command (linear / cubic), the landed-shell bell and
  575's three reward changes: the match ranks them and attributes nothing.
