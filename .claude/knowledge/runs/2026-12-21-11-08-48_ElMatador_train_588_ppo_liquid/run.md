# train_588_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-21 11:08:48 |
| commit at launch | `d7bac787` — docs(decisions): set the born-laid training's rule, read under the unchanged spawn at side 1000 against run 582, stop at save_5 |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_588_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-21 15:44, CSV at 97 k (save_3 written 15:02), read under its own born-laid spawn, sides 500–1000, against
  582 at equal index (north-facing spawn, same world): at 87.5–97 k hit 0.253 ± 0.015 vs 0.006 ± 0.003, kill/ep
  7.82 ± 1.02 vs 0.009, ep 10.3 vs 5.8 s, miss 45 vs 73 m, dry 0.61 vs 0.53, Hc −0.68 vs −0.80. Inside 588 (stationary
  spawn): hit 0.042 (0–12.5 k) → 0.253, first kills at 12.5–25 k, kill/ep 1.0 at 25–37.5 k; 582 flat at 0.005–0.007,
  kill ≤ 0.009. The level gap at index 0 is the spawn's (0.042 vs 0.006); the growth is the policy's. Not read under
  the game's spawn: the decision rule's probes (`--spawn built`, saves 3–5 of both runs) are not run. 21.2 k index/h.
- 2026-12-21 18:14, [measured] (`probes/saves_3_5_built.md`): under the game's spawn (`--spawn built`, gun north), 32 tanks, 32 episodes per cell, 588 against 582 at saves 3 / 4 / 5: side 1000 hits per tank-episode 0.315 ± 0.047 / 0.332 ± 0.057 / 0.262 ± 0.048 vs 0.022 / 0.031 / 0.020 (6.1 / 5.3 / 5.0 se), side 550 2.19 / 2.56 / 2.36 vs 0.131 / 0.150 / 0.132 (18–22 se): the decision rule is carried, what the born-laid spawn teaches holds with the gun north. Hits concentrated: tank-episodes with a hit 0.062–0.068 at side 1000 (582 0.018–0.027), 0.30–0.33 at side 550; no growth from save_3 to save_5. `ev=869578f9 on=physics,action,episode,network,distribution,probe`
- 2026-12-21 18:36, [measured] (`matches/save_5.md`): game match save_5 against 582 save_5, 16 tanks, 8 matches per side, sides 1000 / 500: living tanks dry at 10 s 1.00 for both at both sides, every match all dry within 22 s, player never hit; tanks without a hit 0.98 ± 0.03 vs 0.99 ± 0.02 / 0.88 ± 0.07 vs 0.95 ± 0.06, within the match sd: the rule's game criteria do not separate the two. At side 500 only, hits per tank 1.05 ± 0.68 vs 0.06 ± 0.09 and armed time within 5° of a target 0.34 vs 0.15 (beyond the sd); side 1000 hits 0.09 ± 0.20 vs 0.01 ± 0.02. One seed. `ev=68a4918a on=physics,action,episode,network,distribution,match`
- 2026-12-21 21:30, [measured] (`matches/save_8.md`): game match save_8 (216 k) against save_5 (135 k), 16 tanks, 8 matches per side, sides 1000 / 500: living tanks dry at 10 s 1.00 at both saves and sides, every match all dry within 22 s, player never hit; tanks without a hit 0.98 ± 0.03 vs 0.98 ± 0.03 / 0.83 ± 0.09 vs 0.88 ± 0.07; side 500 hits per tank 1.50 ± 0.90 vs 1.05 ± 0.68, armed time within 5° of a target 0.40 vs 0.34: nothing moves beyond the match sd from 135 k to 216 k. In the CSV, under the born-laid spawn, hit 0.248 (90–105 k), 0.241 ± 0.019 (150–165 k), 0.271 ± 0.007 (210–223 k), kill/ep 7.59 / 6.79 / 8.14, dry 0.59–0.62: the rise from 165 k is not found in game. One seed. `ev=68a4918a on=physics,action,episode,network,distribution,match`
- 2026-12-22 01:35, [measured] (`matches/save_11.md`): game match save_11 (297 k) against save_8 (216 k) and save_5 (135 k), 16 tanks, 8 matches per side, sides 1000 / 500: living tanks dry at 10 s 1.00 at the three saves and both sides, every match all dry within 25 s, player never hit; tanks without a hit 0.98 / 0.98 / 0.98 at side 1000, 0.83 ± 0.06 / 0.83 ± 0.09 / 0.88 ± 0.07 at side 500; side 500 hits per tank 1.64 ± 1.20 / 1.50 ± 0.90 / 1.05 ± 0.68: the game trajectory on three saves is flat within the match sd. Dry gun elevation 8.2° / 5.6° against 2.4–2.7° / 1.7–2.3° (beyond the sd). CSV to 309 k, born-laid spawn: hit 0.246 ± 0.014 (90–165 k) → 0.269 ± 0.014 (270–309 k), dry 0.60 → 0.57, miss 44.9 → 40.1 m. One seed. `ev=68a4918a on=physics,action,episode,network,distribution,match`
