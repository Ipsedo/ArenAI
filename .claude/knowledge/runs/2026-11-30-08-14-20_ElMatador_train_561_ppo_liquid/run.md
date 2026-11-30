# train_561_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-11-30 08:14:20 |
| commit at launch | `bff34760` — refactor(core): drop the unused per-tank vision view-projection buffer |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_561_ppo_liquid` on ElMatador |

## Established facts


## Facts

- 2026-11-30, CSV at 236 k: D bound identical to 557/558/560 up to D 600 (232.8 k), not yet discriminating (557 reached D 650 at 267 k, D 700 at 281 k; 560 never reached D 700). Train hit (rolling, se of 10-row blocks ≈ 0.001-0.003): 150-200 k 0.138 vs 557 0.174, 560 0.123; 200-236 k 0.133 vs 557 0.169, 560 0.104. Between 560 and 557; no game verdict.
