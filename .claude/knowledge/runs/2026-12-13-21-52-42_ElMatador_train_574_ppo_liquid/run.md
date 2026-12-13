# train_574_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-13 21:52:42 |
| commit at launch | `c0b7920c` — feat(agent): reward the shell's passing distance and bell the aim potential |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_574_ppo_liquid` on ElMatador |

## Established facts


- 34 k (2026-12-13, CSV, train rule, one seed): at equal index and frontier state (bin 0, 24–35 k) hit 0.207 vs 0.081 (571) / 0.152 (573), kill/ep 7.6 vs 1.5 / 2.7; kl and clip ×2 vs 571, Hc −0.06 vs +0.06. Parts 1 + 2 confounded. Detail: `analysis.md`.
