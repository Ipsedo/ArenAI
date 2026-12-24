# train_590_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-24 11:18:24 |
| commit at launch | `a6ebaf68` — docs(knowledge): record run 580's game matches at 513 k and 702 k |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_590_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-24 12:29, identity and CSV at 27 k: 588's training with the spawn side drawn in 250–445 m (`--min_spawn_side 250 --max_spawn_side 445`, the one variable; guns born laid, 32 tanks, reward and episode end of 588), launched by the developer through the training gate, binary `cmake-build-release/arenai_agent/arenai_agent_train` built at launch. A diagnostic of what separates 580 from 588. Hypothesis: the sides of 500–1000 m from the first episode, not the born-laid guns, keep 588 from learning to keep its reserve. Rule: game match at saves 5, 8 and 11 against 588 at the same saves (living tanks dry at 10 s 1.00 / 1.00), sides 1000 / 500, 8 matches: under 0.80 by 297 k ⟹ the sides; 0.95 or more ⟹ the born-laid guns; between ⟹ undecided; valid only if hit per shell reaches 580's level (0.19–0.25 at side 500). Stop at save_11. CSV, windows 0–15 k / 15–27 k: `ep` 10.1 / 12.1 s (580 8.8 / 13.3, 588 5.6 / 6.8), hit 0.18 / 0.28 (580 0.09 / 0.19, 588 0.04 / 0.08), `dry` 0.57 / 0.58; nothing separates 580 from 588 on `ep` before 135 k. 22.8 k index/h.
