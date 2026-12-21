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
