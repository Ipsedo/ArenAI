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
- 2026-12-24 19:07, [measured] ([match](matches/save_5.md)): game match save_5 (135 k) against 588, 580 and 570 at the same step count, 16 tanks, 8 matches per side, sides 1000 / 500: living tanks dry at 10 s 1.00 ± 0.00 / 0.99 ± 0.03 (588 1.00 / 1.00, 580 0.72 / 0.65, 570 0.61 / 0.61), every match over all dry in 11–22 s, hit per shell 0.01 / 0.09 (588 0.01 / 0.08, 580 0.02 / 0.19) ⟹ at 135 k the small training sides leave 590 where 588 is, in the rule's « born-laid guns » band; the rule is read at 297 k. The validity guard as written (hit per shell in a match as 580) is not met and is not met by 588 either: the match's hit per shell follows the emptied reserve; training hit 0.345 at 120–135 k (580 0.293, 588 0.248, 582 0.007). One seed. `ev=a6ebaf68 on=reward,episode,curriculum,match`
- 2026-12-24 20:10, [measured] ([match](matches/save_8.md)): game match save_8 (216 k) against 588 save_8, 16 tanks, 8 matches per side, sides 1000 / 500: living tanks dry at 10 s 1.00 ± 0.00 / 0.99 ± 0.03 (588 1.00 / 1.00; 580 0.56 / 0.63 at 189 k, 0.53 / 0.58 at 297 k), every match over all dry in 8–22 s, hit per shell 0.01 / 0.12 (588 0.00 / 0.11) ⟹ nothing moved since save_5, the rule's « born-laid guns » band; read at 297 k. Training `ep` 14.4 s at 210–225 k (580 23.1, 588 10.1). One seed. `ev=a6ebaf68 on=reward,episode,curriculum,match`
