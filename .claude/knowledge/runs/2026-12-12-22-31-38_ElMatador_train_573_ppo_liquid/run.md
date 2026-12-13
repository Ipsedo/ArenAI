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
