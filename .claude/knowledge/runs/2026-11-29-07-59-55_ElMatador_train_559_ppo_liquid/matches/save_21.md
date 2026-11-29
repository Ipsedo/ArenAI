# train_559_ppo_liquid save_21 — game match (2026-11-29 17:19)

save_21 ≈ 567 k, D 900. Binary `build/arenai_agent/arenai_agent_match` 03:38 (`e18fb09c` code, see `probes/save_13.md`). Sides 1000 and 500, 8 matches each, seeds 0-7. Reference: 558 s21 (twin run, same seeds; `558/matches/save_21.md`). Training on the same GPU. One seed per run.

| side 1000 / 500 | 559 s21 | 558 s21 |
|---|---|---|
| alive dry at 10 s | 0.16 / 0.24 | **0.05 / 0.12** |
| alive dry at 30 s | 0.24 / 0.50 | **0.07 / 0.27** |
| time alive dry | 0.38 / 0.66 | **0.17 / 0.48** |
| armed at end / tanks | 0.42 / 0.09 | **0.66 / 0.26** |
| armed within < 5° of a target | **0.23 / 0.30** | 0.20 / 0.27 |
| shells fired / tank | 10.4 / 18.6 | 5.4 / 12.9 |
| hits / tank | **2.80 / 6.02** | 1.59 / 3.45 |
| kills / tank | **0.15 / 0.40** | 0.12 / 0.19 |
| hit / shell | 0.26 / **0.33** | **0.33** / 0.26 |
| tanks without a hit | **0.63 / 0.36** | 0.80 / 0.55 |
| player 1st impact (s) | **2.2 / 4.5** | 74 / 36 |
| armed gun < −5° | **0.02 / 0.03** | 0.03 / 0.04 |

## Reading (worse first, gaps beyond both sd only)
- Worse on « reste dangereux »: dry at 30 s ×3.4 (side 1000) and ×1.9 (side 500), time alive dry +0.18-0.21, armed at end −0.17/−0.24: 559 s21 dumps its reserve sooner (probe: 1st empty reserve 7.9 / 15.1 s vs 16.2 / 24.8 s). Two matches of 8 at side 500 end `all_dry`.
- Better: side 500 hits ×1.7, kills ×2.1, tanks without a hit −0.19; the player is hit within 2-5 s (558: 36-74 s). Side 1000 hits/kills within noise.
- Equal: finding (< 5°), gun hold.
- Prediction of the developer's verdict: more active than 558 s21 (no longer passive) but runs dry early — by the rule « more alive dry at 10/30 s ⟹ worse on reste dangereux », **worse than 558 s21 on endurance, better on combat at side 500**. Neither is a good checkpoint (552 s41 reference not replayed here).
- Labels: none of these checkpoints is labelled; no ranking to check.
