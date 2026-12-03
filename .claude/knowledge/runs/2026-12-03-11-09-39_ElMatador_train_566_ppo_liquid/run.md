# train_566_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-03 11:09:39 |
| commit at launch | `5b481cf0` — feat(agent): learning-progress spawn curriculum |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_566_ppo_liquid` on ElMatador |

## Established facts

- 52 k: curriculum still in uniform bootstrap (`p_bin_*` = 1/6, ≈ 248 episodes), sides uniform 250–1414; hit 0.013 / kill 0.04 / miss 87 m vs 565 0.25 / 7.4 / 17.5 m at 40–55 k; no learning visible yet ([analysis](analysis.md)).
