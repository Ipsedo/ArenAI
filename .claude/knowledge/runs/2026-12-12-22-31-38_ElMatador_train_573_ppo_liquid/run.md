# train_573_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-12 22:31:38 |
| commit at launch | `60b3885b` — feat(agent): cubic response of the turret heading jump |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_573_ppo_liquid` on ElMatador |

## Established facts

- 458 k (save_16), train rules: bin 1 at 163 k, bin 2 at 436 k (571 261 k / 583 k); at 400–460 k hit 0.383 vs 571 0.368, kill/ep 18.6 vs 19.4, miss 22.7 vs 25.1 m, skip 0.03 vs 0.25; all $\alpha$ at floor; option B decision rule (save_48 game match) unread ([analysis](analysis.md)).
- save_16 (432 k) probe side 500 + game match (12-13): nearest < 150 m beyond 39.6° 0.555 ± 0.017 vs 571 0.59–0.63 (−4 to −7 points, protocol needs −10 at s48); game: dry at 30 s 0.28 / 0.29 vs 0.40–0.61 (571 s48, 570 s19 / s36, sides 500 / 1000, beyond sds), kills / tank and hit / shell within sds, armed within 5° 0.15 vs 0.20–0.33 (worse at side 500); probe: emptied by 10 s 0.32 vs 0.56 (571 s19, −4.9 se), off-axis trigger halved ([probe](probes/save_16.md), [match](matches/save_16.md)).
