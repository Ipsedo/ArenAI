# train_562_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-01 00:47:16 |
| commit at launch | `48b3ac5f` — Merge branch 'refs/heads/worktree-agent-af98558c41ce7db9d' into develop |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_562_ppo_liquid` on ElMatador |

## Established facts

- Tests two confounded changes vs 561: scale-free aim potential (knee 15°, `68293724`+`f2d8f44e`) and end-to-end panorama encoder 1024×64 with a 4th conv block, mask learner removed (`c479beec`).
- At 334 k (D 800): curriculum pace identical to 561/557; fire lower than 561 at D 300–600 (1.05–1.37 vs 1.65–1.96); hit ≈ 561 to D 750 (0.178 vs 0.188), D 800 first rows 0.17 vs 0.23 and miss 70 m vs 56 m; ev 0.69–0.73, no KL regime.
- Probe s12 (324 k, D 750): trigger selective (p_al 0.89 / 0.85, p_off 0.06 / 0.05), canon σ wide (0.38 / 0.26 vs 557 s14 0.19 / 0.08), turret < 5° 0.08, hit/shell 0.19 / 0.12 vs 557 s14 (D 850) 0.28 / 0.17, reserve emptied 71-81 %.
