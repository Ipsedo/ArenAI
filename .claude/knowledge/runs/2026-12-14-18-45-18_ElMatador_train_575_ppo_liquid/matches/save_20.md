# Run 575, saves 18 and 20 — game match, against 574 save_20 at equal index

| | |
|---|---|
| saves | save_18 ≈ 486 k, save_20 ≈ 540 k, frontier bin 1 (side 500 never trained); markers 575 saves 11 / 15, 574 save_20 (540 k, same match series), 574 save_11 |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-14 18:28 (inference diff vs 575 = reward only; vs 574 = probe only) |
| setup | game rules, deterministic agent, 16 tanks + idle player, sides 500 and 1000, 8 matches each, seeds 0–7, GPU shared with training 575; 2026-12-15 11:10–12:17 |
| asked | launch gate: 575 saves 18 and 20, 574 save_20 as the equal-index reference |

Written before the launch: if 575 still progresses in game, at save_20 side 500 living tanks dry at 30 s fall under
0.28 or armed time on a target rises above 0.13; otherwise they stay at save_15's 0.41 ± 0.13 and 0.09 ± 0.04.

Mean ± sd over matches, side 500 (side 1000 in brackets).

| criterion | 575 s20 | 575 s18 | 575 s15 | 575 s11 | 574 s20 | 574 s11 |
|---|---|---|---|---|---|---|
| armed time within 5° of a target ↑ | 0.08 ± 0.05 (0.06) | 0.07 ± 0.04 (0.08) | 0.09 ± 0.04 (0.09) | 0.08 ± 0.04 (0.05) | **0.21** ± 0.08 (0.19) | 0.19 ± 0.05 (0.17) |
| living tanks dry at 10 s ↓ | 0.28 ± 0.10 (0.20) | 0.34 ± 0.11 (0.33) | 0.23 ± 0.11 (0.25) | 0.40 ± 0.05 (0.37) | **0.03** ± 0.04 (0.01) | 0.22 ± 0.13 (0.28) |
| living tanks dry at 30 s ↓ | 0.42 ± 0.14 (0.36) | 0.53 ± 0.10 (0.47) | 0.41 ± 0.13 (0.39) | 0.65 ± 0.09 (0.50) | **0.04** ± 0.06 (0.01) | 0.33 ± 0.14 (0.43) |
| living tanks dry at 60 s ↓ | 0.52 ± 0.14 (0.44) | 0.62 ± 0.13 (0.53) | 0.53 ± 0.15 (0.47) | 0.82 ± 0.08 (0.69) | **0.04** ± 0.06 (0.01) | 0.41 ± 0.14 (0.45) |
| armed tanks at the end / tanks ↑ | 0.18 ± 0.11 (0.33) | 0.15 ± 0.11 (0.24) | 0.15 ± 0.12 (0.22) | 0.09 ± 0.06 (0.12) | **0.57** ± 0.09 (0.83) | 0.27 ± 0.08 (0.34) |
| impacts on the idle player ↑ | 6.6 ± 7.5, killed 4 / 8 (1.8, 1 / 8) | **7.5** ± 5.2, 5 / 8 (1.8, 1 / 8) | 5.0 ± 7.0, 3 / 8 (2.1, 1 / 8) | 7.3 ± 7.8, 4 / 8 (7.5, 4 / 8) | 0 (0) | 0 (0) |
| hits / tank ↑ | 3.33 ± 0.69 (0.30) | 4.08 ± 1.12 (0.12) | 3.82 ± 1.85 (0.66) | 3.14 ± 0.73 (0.88) | 3.79 ± 0.52 (0.86) | **4.40** ± 0.75 (0.94) |
| kills / tank ↑ | 0.27 ± 0.07 (0.02) | **0.35** ± 0.08 (0.01) | 0.30 ± 0.13 (0.05) | 0.27 ± 0.09 (0.06) | 0.32 ± 0.05 (0.08) | **0.35** ± 0.05 (0.07) |
| shells fired / tank | 13.6 ± 1.6 (7.8) | 15.3 ± 2.8 (8.1) | 14.6 ± 3.9 (9.4) | 14.3 ± 1.7 (10.7) | 6.9 ± 0.9 (2.6) | 13.3 ± 1.7 (8.1) |
| hit / shell ↑ | 0.24 ± 0.04 (0.04) | 0.26 ± 0.03 (0.02) | 0.25 ± 0.08 (0.06) | 0.22 ± 0.03 (0.07) | **0.55** ± 0.06 (0.30) | 0.33 ± 0.04 (0.11) |
| armed gun under −5° ↓ | 0.53 ± 0.17 (0.55) | 0.43 ± 0.22 (0.46) | 0.24 ± 0.23 (0.23) | 0.65 ± 0.17 (0.75) | 0.31 ± 0.11 (0.27) | **0.06** ± 0.06 (0.06) |
| armed gun elevation, median (°) | −10.4 (−11.3) | −8.2 (−7.1) | +1.1 (+4.2) | −21.5 (−21.2) | −1.3 (−0.5) | +3.1 (+2.7) |

- **Not progressing**: save_20 reads 0.42 ± 0.14 dry at 30 s and 0.08 ± 0.05 on a target, inside save_15's sds.
  From save_11 to save_20 (297 k → 540 k) time on a target 0.07–0.09, hit / shell 0.22–0.26, kills / tank
  0.27–0.35, all within the sds; the dry shares of save_11 were the outlier. The low gun returns (armed gun under
  −5°: 0.65 / 0.24 / 0.43 / 0.53 at saves 11 / 15 / 18 / 20).
- Against 574 save_20, equal index, same seeds, beyond both sds on side 500: dry at 10 / 30 / 60 s 0.28 / 0.42 /
  0.52 vs 0.03 / 0.04 / 0.04, armed tanks at the end 0.18 vs 0.57, time on a target 0.08 vs 0.21, hit / shell 0.24
  vs 0.55, twice the shells for the same kills (13.6 vs 6.9 per tank, kills / tank 0.27 vs 0.32 within the sds).
- Better than 574 save_20 on one criterion: the idle player is hit (killed 4 / 8 and 5 / 8 at side 500, 1 / 8 at
  side 1000) where 574 never hits it.

| side 500, gun line at fire | 575 s20 | 575 s15 | 574 s20 | 574 s11 |
|---|---|---|---|---|
| shots fired under 3 m of an enemy (bell's top + shoulder) ↑ | 0.19 | 0.21 | **0.62** | 0.34 |
| shots fired 32 m or more from any enemy ↓ | 0.40 ± 0.08 | 0.42 ± 0.16 | **0.21** ± 0.09 | 0.32 ± 0.11 |
| shots fired in the first 10 s ↓ | 0.48 | 0.49 | **0.25** | 0.43 |
| armed time, nearest enemy beyond 22.5° of the gun | 0.29 ± 0.13 | 0.45 ± 0.19 | 0.38 ± 0.07 | 0.52 ± 0.14 |

`match_gun_reading.py`. 575 fires 0.19–0.21 of its shells with the gun line under 3 m of an enemy at saves 15 and
20; 574 goes 0.34 → 0.62 from save_11 to save_20.

Labels: none on 574 or 575. Scope: one seed per run; 575 differs from 574 by three changes (G5 imposed), nothing is
attributable to one of them. Prediction of the game verdict: 575 save_20 still empties its reserve early and
sweeps with a low gun; no better than its save_15.

## Against 570 save_36, the lineage's best by game match (same seeds, sides, match count; its exports of 2026-12-07)

| side 500 (side 1000) | 575 s20 | 574 s20 | 570 s36 |
|---|---|---|---|
| kills / tank ↑ | 0.27 ± 0.07 (0.02) | 0.32 ± 0.05 (0.08) | **0.42** ± 0.08 (0.07) |
| hits / tank ↑ | 3.33 ± 0.69 (0.30) | 3.79 ± 0.52 (0.86) | **7.27** ± 1.52 (1.52) |
| impacts on the idle player ↑ | 6.6 ± 7.5, killed 4 / 8 | 0 | **14.1** ± 6.7, killed 6 / 8 |
| armed time within 5° of a target ↑ | 0.08 ± 0.05 (0.06) | 0.21 ± 0.08 (0.19) | **0.25** ± 0.12 (0.29) |
| living tanks dry at 30 s ↓ | 0.42 ± 0.14 (0.36) | **0.04** ± 0.06 (0.01) | 0.51 ± 0.11 (0.40) |
| hit / shell ↑ | 0.24 ± 0.04 (0.04) | **0.55** ± 0.06 (0.30) | 0.33 ± 0.03 (0.14) |
| armed gun under −5° ↓ | 0.53 ± 0.17 | 0.31 ± 0.11 | **0.12** ± 0.08 |

Neither bell run reaches 570 save_36 on kills, hits or the idle player (side 500, beyond both sds on hits / tank;
kills / tank beyond both sds for 575, touching them for 574). 574 save_20 is the first checkpoint of the 564+
lineage under 0.10 dry at 30 s and above 0.5 hit / shell; 561 save_30 and 552 save_26 read so before with a
near-mute trigger and a low gun (armed within 5° 0.04–0.05, gun under −5° 0.87–0.88), which 574 save_20 does not
show (0.21 and 0.31).
