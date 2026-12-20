# train_586_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-20 09:42:24 |
| commit at launch | `2b43e645` — revert(agent): keep a dry tank alive in training, back to run 584's all-dry episode end |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_586_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-20, save_4 (108 k) side 290 against 584 save_4 ([probes/save_4.md](probes/save_4.md)): rule « emptied < 0.71 and hit/shell ≥ 0.30 » refuted — emptied 0.82 vs 0.71 (confounded by episode length 22.7 vs 8.8 s), hit/shell 0.265 vs 0.298 (−2.4 se), aligned p_fire 0.80 vs 0.90, opening dump unchanged (10.7 vs 11.1 shells by 3 s), canon σ 0.28 vs 0.035.
