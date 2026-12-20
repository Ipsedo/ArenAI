# train_585_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-19 19:52:19 |
| commit at launch | `14467c65` — feat(agent): kill a disarmed tank in training, in place of the all-dry episode end |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_585_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-20, CSV at 252 k (save_9): `starved` flat 0.93–0.95 from start to end; lifetime `s`
  5.6 → 8.0 s between 100–142 k and 200–252 k at equal spawn bin; `fire` ≥ 0.30 (trigger kept);
  bin 2 opens at 142 k (584: 64 k). No probe yet. `analysis.md`.
