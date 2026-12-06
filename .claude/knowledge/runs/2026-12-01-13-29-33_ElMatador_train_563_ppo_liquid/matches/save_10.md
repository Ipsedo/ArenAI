# Game match — run 563 save_10 (≈ 270 k, D 650) vs run 562 save_10

Binary `build/arenai_agent/arenai_agent_match` built 13:11 from `1da556b6` (= 563's code; 562's
inference and model code identical, only training code differs). Sides 1000 / 500, 8 matches,
seeds 0–7, deterministic, game economy. Exports: `outputs/train_56{3,2}_ppo_liquid/matches/save_10_side*`.
Run 563 = pieces 8 (aim potential on the nearest living enemy in sight) + 9 (`gae_lambda` 0.8),
confounded, imposed by the developer (G5); one seed each.

| criterion (side 1000 / 500) | 563 s10 | 562 s10 |
|---|---|---|
| alive dry at 10 s | 0.94 / 0.91 | **0.31 / 0.30** |
| matches ending all_dry | 8/8 / 8/8 | **2/8 / 3/8** |
| duration (s) | 37 / 24 | **261 / 245** |
| armed within 5° of a target | **0.18 / 0.32** | 0.07 / 0.07 |
| 1st target < 5° (s) | **2.2 / 1.4** | 3.2 / 2.6 |
| hit / shell | 0.08 / 0.20 | **0.18 / 0.26** |
| kills / tank | 0.09 / 0.24 | **0.20 / 0.36** |
| shells fired / tank | 11.9 / 16.1 | 12.4 / 16.8 |
| player killed | 0.38 / 0.62 | 0.62 / 0.62 |
| armed gun < −5° | **0.45 / 0.45** | 0.74 / 0.73 |

Worse first: 563 empties its reserve within ≈ 10 s (dry at 10 s 0.91–0.94 vs 0.30–0.31, beyond
both sds) and every match ends all_dry: worse on « reste dangereux ». hit / shell lower beyond
both sds at side 1000 (0.08 ± 0.04 vs 0.18 ± 0.08), within sds at side 500; kills / tank lower
within sds. Better beyond both sds: armed time with the gun within 5° of a target ×2.6 / ×4.6,
first target found sooner, gun held less low.

Reading: the turret now goes to a target (piece 8 does what it targets) but the trigger fires the
whole reserve at once with low accuracy. Decision rule of the plan (gun on the nearest and
kills / tank above 562 beyond both sds, without more dry tanks at 10 / 30 s): **not met**.
Prediction of the developer's verdict: worse than 562 in game (dry after a few seconds). One
seed; the two pieces are not separable.
