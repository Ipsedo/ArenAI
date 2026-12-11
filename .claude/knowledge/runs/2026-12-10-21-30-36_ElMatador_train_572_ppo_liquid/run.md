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
- save_10 (270 k) probe, side 300, sampled, vs 571 save_10: the starting reserve is fired from the first decision in both (9.0 vs 9.6 shells per tank by 3 s, 13.3 vs 13.4 by 5 s); 572 empties ≈ 1 s later (per-episode median 6.9 ± 1.1 vs 5.7 ± 0.9 s; emptied by 10 s 0.38 ± 0.05 vs 0.46 ± 0.06, −3.0 se) at equal hit / shell (0.377 vs 0.364) — one seed, one save, seed spread unknown; opening salvo unchanged. 571's `config.json` missing ⟹ probed through a scratchpad run view. [probe](probes/save_10.md)
- 649 k (save_24), CSV: bins 1 / 2 / 3 open at 125 / 235 / 556 k (571 261 / 583 / 885 k, 570 164 / 352 / 617 k; one seed each, lead not established). At equal frontier state the train outcome = 571 (bin 2: hit 0.353 vs 0.353, kill/ep 17.3 vs 17.9, miss 28.1 vs 27.7 m; bin 3 start: 0.326 / 15.7 vs 0.333 / 16.4 at side 511 vs 472). `dry` at equal bin within noise of 571 (signs alternate, largest gap 2.1 se). `r` halves from 400 k (0.0124 → 0.0053) = per-decision dilution by episodes 38 → 70 s with fire 0.95 → 0.47 (lineage pattern at bin 2: 571 78 s / 0.47) plus bin-3 sides, per-episode outcome flat to 556 k. KL regime 315–445 k (skip peak 0.184 at 437 k, 0.10 at the end). `alpha_canon_x` off its floor from ≈ 460 k (1.9e-4, rising). Reserve emptying time still unread since save_10; decision rule (game matches save_32 / save_48) pending. [analysis](analysis.md)
- 2026-12-11 11:37: the developer shipped save_15 as the game's only PPO liquid preset (`95fd1ad9`); no verbatim verdict recorded, no game match on 572.
