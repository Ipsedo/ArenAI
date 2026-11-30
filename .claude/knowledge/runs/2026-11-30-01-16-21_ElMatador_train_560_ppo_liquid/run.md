# train_560_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-11-30 01:16:21 |
| commit at launch | `8be10f68` — feat(agent): shape the reward with a hit-probability potential, drop the aim-mask supervision |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_560_ppo_liquid` on ElMatador |

## Established facts

- 385 k (CSV, `analysis.md`): confounded vs 557 (vision 7→4) and 558 (mask removed); curriculum stuck at D 650 ≥ 104 k (557/558 left at 281 k); hit 0.10 at D 650 vs 0.22/0.18; trigger not collapsed (Hd 0.56, fire 0.98); `aim_p` ≈ 0.006 beyond D 450.
- Game s11/s14 (`matches/save_14.md`): below 558 s14 and 557 s14 on combat (hit/shell 0.09/0.17 vs 0.24/0.32 and 0.18/0.30; kills/tank 0.06/0.17 vs 0.12/0.35), ends all_dry 6/8 and 8/8; no early dump at s14 (dry@10 s 0.09/0.19); gun s11 −26°, s14 +17°.
