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
- 289 k (2026-12-14, CSV, train rule): bin 1 at 78 k (571 261 k, 573 163 k), bin 2 closed; early lead gone — hit / kill/ep at 230–290 k 0.326 / 16.8 vs 571 0.333 / 16.2 (within sd), 573 0.362 / 17.1; landed miss 29 vs 22–24 m; KL regime from ≈ 100 k (skip 0.25, Hc −0.73), `alpha_canon_x` off floor from 112 k. Detail: `analysis.md`.
