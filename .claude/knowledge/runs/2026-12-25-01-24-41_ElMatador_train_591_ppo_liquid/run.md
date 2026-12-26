# train_591_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-25 01:24:41 |
| commit at launch | `c6ef3891` — docs(plan): move the formulation plan to the guns-north control run |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_591_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-25 12:25, identity and CSV at 262 k: the control run of the formulation plan's test D, launched by the developer through the training gate. Training code is 582's (`952d78a9`, binary `cmake-build-582/arenai_agent_train`, not the commit at launch) with the spawn side drawn in 250–445 m (`--min_spawn_side 250 --max_spawn_side 445`): guns north at the first observation, the one variable against 590 (guns born laid). Rule: game match at saves 5, 8 and 11 against 590 (living tanks dry at 10 s 1.00 / 0.99) and 580, sides 1000 / 500, 8 matches: under 0.80 by 297 k ⟹ the born-laid guns are the cause of the emptied reserve; 0.95 or more ⟹ neither the sides nor the guns alone; valid only if 591 hits in a match as 580 does (0.19–0.25 hit per shell at side 500). Match binary `outputs/train_591_ppo_liquid/match_bin/`, built at `952d78a9`. With guns north in sides of 250–445 m the run learns to hit: training hit per shell 0.24 at 120–135 k, 0.30 at 240–262 k (582, sides 500–1000 m: 0.007 at 136 k).
- 2026-12-25 12:50, [measured] ([match](matches/save_5.md)): game match save_5 (135 k), 16 tanks, 8 matches per side, sides 1000 / 500: living tanks dry at 10 s 0.73 ± 0.07 / 0.83 ± 0.11 (590 1.00 / 0.99, 580 0.72 / 0.65), hit per shell 0.03 / 0.07: the guard is not met at this save; armed gun under −5° 0.58 / 0.56 of the time (590 0.12 / 0.08). One seed. `ev=952d78a9 on=reward,episode,curriculum,match`
- 2026-12-25 12:50, [measured] ([match](matches/save_8.md)): game match save_8 (216 k), same protocol: living tanks dry at 10 s 0.43 ± 0.18 / 0.59 ± 0.14 (590 1.00 / 0.99; 580 0.56 / 0.63 at 189 k), hit per shell 0.10 / 0.26, the guard met; armed gun under −5° 0.58 / 0.50, turret commands in one direction 0.74 / 0.69, as 580. Training `ep` 12.3 s at 200–216 k does not separate 591 from 590 (14.4 s) while the match does. One seed. `ev=952d78a9 on=reward,episode,curriculum,match`
- 2026-12-25 13:55, [measured] ([match](matches/save_11.md)): game match save_11 (297 k), same protocol: living tanks dry at 10 s 0.69 ± 0.19 / 0.78 ± 0.08 (590 1.00 / 0.99, 580 0.53 / 0.58), hit per shell 0.04 / 0.22, the guard met ⟹ by the rule's letter the born-laid guns are what makes 590 empty its reserve at 135–297 k. One seed; thin margin at side 500 (0.78 ± 0.08 against the 0.80 bar), and the reading went back up from save_8 beyond the sd of both columns, above 580 at side 500 beyond the sd; the low gun and the one-way sweep of save_8 are gone (armed gun under −5° 0.14 / 0.16). 591 past 297 k is not read. `ev=952d78a9 on=reward,episode,curriculum,match`
- 2026-12-26, [measured] ([match](matches/save_19.md)): game match save_19 (513 k), same protocol: living tanks dry at 10 s 0.34 ± 0.08 / 0.33 ± 0.15 (580 at 513 k 0.40 ± 0.14 / 0.42 ± 0.17: inside the sds, undecided), hit per shell 0.17 / 0.34, the guard met; dry at 30 s 0.53 / 0.71; fast one-way sweep back (median command 0.55 / 0.42, as 580). One seed. `ev=952d78a9 on=reward,episode,curriculum,match`
