# Run 575, save_15 — game match (last save at 2026-12-15 07:20)

| | |
|---|---|
| save | save_15, index ≈ 405 k; markers 575 save_11 (297 k) and 574 save_11 (297 k): no 574 match at equal index |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-14 18:28 (same build as the probe; inference diff vs the run = reward only) |
| setup | game rules, deterministic agent, 16 tanks + idle player, sides 500 and 1000, 8 matches each, seeds 0–7, GPU shared with training 575; 07:49–08:12 (2026-12-15) |

Mean ± sd over matches, side 500 (side 1000 in brackets).

| criterion | 575 s15 | 575 s11 | 574 s11 |
|---|---|---|---|
| armed time within 5° of a target ↑ | 0.09 ± 0.04 (0.09) | 0.08 ± 0.04 (0.05) | **0.19** ± 0.05 (0.17) |
| living tanks dry at 10 s ↓ | 0.23 ± 0.11 (0.25) | 0.40 ± 0.05 (0.37) | 0.22 ± 0.13 (0.28) |
| living tanks dry at 30 s ↓ | 0.41 ± 0.13 (0.39) | 0.65 ± 0.09 (0.50) | 0.33 ± 0.14 (0.43) |
| living tanks dry at 60 s ↓ | 0.53 ± 0.15 (0.47) | 0.82 ± 0.08 (0.69) | 0.41 ± 0.14 (0.45) |
| impacts on the idle player ↑ | 5.0 ± 7.0, killed 3 / 8 (2.1 ± 6.0, 1 / 8) | 7.3 ± 7.8, 4 / 8 (7.5, 4 / 8) | 0 (0) |
| hits / tank ↑ | 3.82 ± 1.85 (0.66) | 3.14 ± 0.73 (0.88) | 4.40 ± 0.75 (0.94) |
| kills / tank ↑ | 0.30 ± 0.13 (0.05) | 0.27 ± 0.09 (0.06) | 0.35 ± 0.05 (0.07) |
| hit / shell ↑ | 0.25 ± 0.08 (0.06) | 0.22 ± 0.03 (0.07) | 0.33 ± 0.04 (0.11) |
| armed gun under −5° ↓ | 0.24 ± 0.23 (0.23 ± 0.17) | 0.65 ± 0.17 (0.75) | **0.06** ± 0.06 (0.06) |
| armed gun elevation, median (°) | +1.1 ± 14.0 (+4.2) | −21.5 (−21.2) | +3.1 (+2.7) |

- Against its own save_11: fewer tanks dry at 10, 30 and 60 s (beyond both sds on side 500) and the gun low on
  0.24 of armed time instead of 0.65; hits and kills within the sds.
- Against 574 save_11 (108 k earlier): still less armed time on a target (beyond both sds on side 500); dry
  shares, hits, kills and hit / shell within the sds; the gun low on 0.24 of armed time against 0.06, with a
  match-to-match sd of 0.23.
- The idle player is hit in 3 matches of 8 at side 500 and 1 of 8 at side 1000, from 27–29 m.
- Trajectory: two saves played; the low gun moves with the save (probe, train rules: 0.01 / 0.12 / 0.31 / 0.08 of
  decisions under −20° at saves 2 / 9 / 11 / 15).
- Labels: none on 574 or 575. Scope: one seed, three changes confounded (G5 imposed).

## Where the shells leave from, and where the armed time goes (side 500)

`.claude/skills/game-match/scripts/match_gun_reading.py`; mean ± sd over 8 matches. A shot is placed by the gun at
fire: the enemy closest to its axis (`best_angle`, straight line, no line of sight) and that enemy's distance; a
hit within 2 s is credited to the tank's latest uncredited shot (the credited hit / shell equals the match table's).

Rivals written before the reading for the emptied reserve: shots that leave far from any enemy; shots from the
bell's foot (gun line 3–6 m off, still paid above zero); well-laid shots that miss.

| shots fired with … | 575 s15: share / hit per shell / share of misses | 575 s11 | 574 s11 |
|---|---|---|---|
| an enemy in the field under 100 m | 0.32 ± 0.09 / 0.59 / 0.18 | 0.28 / 0.59 / 0.14 | 0.25 / **0.70** / 0.11 |
| an enemy in the field at 100–150 m | 0.13 ± 0.08 / 0.16 / 0.15 | 0.12 / 0.18 / 0.13 | 0.18 / **0.47** / 0.15 |
| an enemy in the field beyond 150 m | 0.25 ± 0.08 / 0.10 / 0.31 | 0.35 / 0.08 / 0.41 | 0.39 / 0.14 / 0.49 |
| no enemy within 22.5° of the gun | 0.30 ± 0.13 / 0.01 / 0.36 | 0.25 / 0.01 / 0.31 | **0.18** ± 0.09 / 0.04 / 0.26 |

- By the gun line's miss at fire: top + shoulder (under 3 m) 0.21 of 575 s15's shots (574 s11 0.34), foot 3–6 m
  0.16 (hit / shell 0.39, 0.14 of the misses), well and beyond 0.63 (0.80 of the misses; 574 s11 0.51 and 0.73).
- Median angle at fire: 2.1° under 100 m, 2.7° at 100–150 m, 5.6° beyond 150 m (574 s11: 1.2° / 1.3° / 4.0°).
- Shells fired per tank by 3 s / 10 s: 2.3 / 7.2 (575 s11 3.5 / 9.1, 574 s11 2.3 / 5.6); 0.49 of the shots leave in
  the first 10 s (0.64, 0.43).

| armed time spent … | 575 s15 | 575 s11 | 574 s11 |
|---|---|---|---|
| on a target (gun within 5°) ↑ | 0.09 ± 0.04 | 0.08 ± 0.04 | **0.19** ± 0.05 |
| gun under −5° ↓ | 0.23 ± 0.23 | 0.65 ± 0.17 | **0.06** ± 0.06 |
| nearest enemy beyond 150 m | 0.17 ± 0.12 | 0.05 ± 0.05 | 0.20 ± 0.14 |
| nearest enemy off the field (beyond 22.5° in yaw) ↓ | 0.45 ± 0.19 | 0.20 ± 0.14 | 0.52 ± 0.14 |
| enemy in the field, gun not within 5° ↓ | 0.06 ± 0.05 | 0.02 ± 0.01 | 0.03 ± 0.02 |

- Established: the emptied reserve is not the bell's foot. Two thirds of the missed shells leave with no enemy in
  the gun's field (0.36) or at an enemy beyond 150 m (0.31), where a shell hits 0.01 and 0.10 of the time; the
  foot carries 0.14 of the misses.
- Established: armed time off a target is an enemy left off the field (0.45–0.52 in 574 s11 and 575 s15) or the
  low gun (575); an enemy in the field and not laid is 0.02–0.06 of it.
- Established: at 100–150 m 575 hits a third as often as 574 s11 (0.16–0.18 vs 0.47), firing 2.7° off against 1.3°.
- Lay in game by distance (`lay_by_distance.py`, deterministic): `../probes/save_15.md`.
