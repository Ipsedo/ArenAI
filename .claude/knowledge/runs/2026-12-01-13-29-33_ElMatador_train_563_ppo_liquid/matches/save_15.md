# Game match — run 563 save_15 (≈ 405 k, D 900) vs 563 save_10 and 562 save_10

Binary `build/arenai_agent/arenai_agent_match` built 13:11 from `1da556b6` (= 563's code, same as the
save_10 match). Sides 1000 / 500, 8 matches, seeds 0–7, deterministic, game economy. Exports:
`outputs/train_563_ppo_liquid/matches/save_15_side*`. Reference 562 s10 (not equal D: no 562 s15 match);
one seed, pieces 8 + 9 confounded.

| criterion (side 1000 / 500) | 563 s15 | 563 s10 | 562 s10 |
|---|---|---|---|
| alive dry at 10 s | 0.47 / 0.50 | 0.94 / 0.91 | **0.31 / 0.30** |
| alive dry at 30 s | 0.64 / 0.82 | 0.96 / 1.00 | **0.51 / 0.59** |
| matches ending all_dry | 5/8 / 5/8 | 8/8 / 8/8 | **2/8 / 3/8** |
| duration (s) | 231 / 139 | 37 / 24 | **261 / 245** |
| armed within 5° of a target | 0.11 / 0.17 | **0.18 / 0.32** | 0.07 / 0.07 |
| hit / shell | 0.11 / 0.24 | 0.08 / 0.20 | **0.18 / 0.26** |
| kills / tank | 0.10 / 0.31 | 0.09 / 0.24 | **0.20 / 0.36** |
| shells fired / tank | 12.3 / 16.7 | 11.9 / 16.1 | 12.4 / 16.8 |
| player killed | 0.50 / 0.62 | **0.38** / 0.62 | 0.62 / 0.62 |
| armed gun < −5° | 0.55 / 0.57 | **0.45 / 0.45** | 0.74 / 0.73 |

Worse first: vs 562 s10, alive dry at 10 s 0.47 / 0.50 vs 0.30–0.31 beyond both sds on both sides ⟹
worse on « reste dangereux »; kills / tank 0.10 vs 0.20 at side 1000 beyond both sds; hit / shell within sds.
Better than 562 s10 beyond both sds: on-target armed time at side 500 (0.17 vs 0.07), gun held less low.
Vs 563 s10: dump halved (dry at 10 s 0.94 → 0.47, beyond sds), on-target time lower (0.18 → 0.11,
0.32 → 0.17), hit / shell and kills within sds.

Reading: the trigger turn seen in the CSV since 275 k reaches the game: the reserve lasts, but the
turret's on-target gain shrank as the dump receded, and 562 s10 still empties less. Prediction of the
developer's verdict: worse than 562, less bad than 563 s10. Labels: 562 latest save labelled bad (sweep,
no aim) — no conflict with this ranking (562 ranked on economy, not aim).
