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
- 2026-12-21 18:14, [measured] (`probes/saves_3_5_built.md`): under the game's spawn (`--spawn built`, gun north), 32 tanks, 32 episodes per cell, 588 against 582 at saves 3 / 4 / 5: side 1000 hits per tank-episode 0.315 ± 0.047 / 0.332 ± 0.057 / 0.262 ± 0.048 vs 0.022 / 0.031 / 0.020 (6.1 / 5.3 / 5.0 se), side 550 2.19 / 2.56 / 2.36 vs 0.131 / 0.150 / 0.132 (18–22 se): the decision rule is carried, what the born-laid spawn teaches holds with the gun north. Hits concentrated: tank-episodes with a hit 0.062–0.068 at side 1000 (582 0.018–0.027), 0.30–0.33 at side 550; no growth from save_3 to save_5. Game match save_5 vs 582 save_5 not played. `ev=869578f9 on=physics,action,episode,network,distribution,probe`
