# train_572_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-10 21:30:36 |
| commit at launch | `d05df503` — feat(agent): raise the default discount factor to 0.9995 |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_572_ppo_liquid` on ElMatador |

## Established facts

- 274 k (save_10): single variable vs 571 = $\gamma$ 0.998 → 0.9995 (`d05df503`, hyperparameter defaults only). `dry` at equal spawn bin superposed on 571 (bin 0: 0.84 → 0.68 vs 0.83 → 0.72, gaps ≤ 0.04 under the row sd): no effect of the horizon on the reserve readable in the CSV; timing of the emptying not readable (probe needed). Bin 1 at 125 k, bin 2 at 235 k (571 261 k / 583 k, one seed each); bin-0 hit = 571 to 120 k, all-sides hit lower after (side-confounded); skip 0.013, α floored from 150 k; early-stop criteria cleared. [analysis](analysis.md)
