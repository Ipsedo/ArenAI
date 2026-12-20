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
- 2026-12-20, save_5 (135 k) sides 290 / 425 against 584 save_5 ([probes/save_5.md](probes/save_5.md)): hit/shell equal (0.296 / 0.233 vs 0.295 / 0.231), off-axis p_fire lower (0.50 / 0.43 vs 0.69 / 0.56), shells by 3 s equal at 290 and −2.3 se at 425, emptied by 10 s 0.45 / 0.72 vs 0.74 / 0.90 with episodes 3× longer, canon σ ~7× 584's.
