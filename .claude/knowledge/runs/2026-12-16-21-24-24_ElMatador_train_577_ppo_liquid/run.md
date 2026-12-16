# train_577_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-16 21:24:24 |
| commit at launch | `ab7eff7f` — feat(agent): scale the aim potential to 1 in the training reward |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_577_ppo_liquid` on ElMatador |

## Established facts

- Row 24 of `metrics.csv` (2026-12-16 22:19): hit 0.034 flat like 576 (0.048) vs 570 0.208 at the same row; kill/ep
  0.0 vs 570 5.19; `phi_share` 0.86 at c = 1 (576: 1.01 at c = 7). The start removal test's pass of c = 1 (aligned
  shot +3.7 se coded) did not predict learning. 577 vs 576 differ by c alone; both carry the decor, 570 does not.
