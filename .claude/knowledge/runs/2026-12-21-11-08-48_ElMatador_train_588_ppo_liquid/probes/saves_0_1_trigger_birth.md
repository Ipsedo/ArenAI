# train_588 — what lifts the trigger between 0 and 54 k

Run 588 (`d7bac787`), probed 2026-12-23 11:55–12:11 with `build/arenai_agent/arenai_agent_probe` (built 12-22
18:37, `--spawn laid_drawn --features`, 64 episodes, 7 min 16 s and 8 min 04 s per pair of sides): save_0 and
save_1 (27 k) under the training's spawn, sides 550 / 1000, `save_{0,1}_side{550,1000}_laid_drawn_64ep_feat`;
read beside save_2 (54 k) and save_5 (135 k) `…_laid_drawn_64ep_feat`, 588 save_0 under the game's spawn
(`save_0_side550_built_64ep_feat`, `save_0_side1000_built_16ep_feat`) and the untrained 582 save_0
(`save_0_side{550,1000}_laid_drawn_32ep_ranked`). Sampled, 32 tanks, 10 shells.
`rl-hypothesis/scripts/fire_bias_gradient.py` (push $A\,(\text{fire} - p_\text{fire})$ × 1000 per armed decision,
se by tank life) and `fire_logit_parts.py` (the head's exact step, the split of the logit's rise).

## Verdict

The trigger's rise is done by 27 k: armed fire probability 0.500 at save_0, 0.766 / 0.754 on axis and
0.759 / 0.748 at 20° or more at save_1, 0.790 / 0.753 and 0.768 / 0.720 at save_2. It is the fire head's own
lesson: of the mean armed logit's rise from save_0 to save_1, +1.170 / +1.120, the head's weights carry
+1.109 / +1.060, the bias +0.054, the cell's output moved under the first head +0.007 / +0.006. From the first
decision the push summed over every armed decision is positive, carried by the hit pay of the shots within 5°,
and the head's step moves every angle alike because the cell's output is the same on every armed decision
(cosine of the on-axis and off-axis mean outputs 0.99, off-axis move per on-axis move 1.08 / 1.09 at save_0).
With guns born north the same push is null at birth and the trigger of 582 stays at 0.51 at 27 k.

Rule written before the launch (hits on the axis lift the trigger ⟹ push over all armed decisions above 2 se
at 27 k, carried by the shots within 5°): met, +7.9 ± 3.0 / +7.9 ± 3.0 (2.7 se each), share of the shots within
5° 1.12 / 1.05. Known answer met on 588 save_0: fire probability 0.500, push over all armed decisions
+12.9 ± 2.4 / +5.6 ± 2.4 against +7.4 ± 3.3 / +5.6 ± 3.4 on the untrained 582 save_0 (1.3 se apart at most).

## Push per armed decision × 1000, sides 550 / 1000

| save, spawn | all armed | events' part | aim help's (cut included) | critic's | within 5° | 20° or more | share of the shots within 5° |
|---|---|---|---|---|---|---|---|
| 588 save_0, game's (north) | −0.1 ± 2.3 / −3.4 ± 4.6 | +1.1 ± 0.7 / −1.7 ± 0.9 | +2.7 ± 1.0 / +0.5 ± 1.5 | −4.0 ± 2.2 / −2.4 ± 4.6 | +5.4 ± 5.5 / −5.0 ± 11.7 | +2.6 ± 3.8 / −7.6 ± 7.6 | — |
| 582 save_0, training's | +7.4 ± 3.3 / +5.6 ± 3.4 | +8.8 ± 1.6 / +5.1 ± 1.3 | +1.8 ± 0.8 / −1.0 ± 0.9 | −0.8 ± 2.6 / +0.7 ± 2.7 | +26.0 ± 6.9 / +19.3 ± 7.6 | −3.4 ± 7.5 / +5.4 ± 7.9 | 1.04 / 1.04 |
| 588 save_0, training's | +12.9 ± 2.4 / +5.6 ± 2.4 | +9.4 ± 1.1 / +4.2 ± 0.9 | +0.5 ± 0.7 / +1.0 ± 0.7 | +2.9 ± 2.0 / +0.4 ± 2.2 | +32.1 ± 5.4 / +20.9 ± 5.0 | +5.9 ± 5.5 / +0.5 ± 5.8 | 0.75 / 1.17 |
| 588 save_1 (27 k), training's | +7.9 ± 3.0 / +7.9 ± 3.0 | +9.9 ± 3.2 / +7.9 ± 2.3 | −1.2 ± 0.7 / −0.4 ± 1.2 | −0.8 ± 1.4 / +0.3 ± 2.3 | +17.3 ± 5.1 / +18.2 ± 5.4 | +1.7 ± 4.5 / −12.5 ± 5.1 | 1.12 / 1.05 |
| 588 save_2 (54 k), training's | +9.1 ± 2.6 / +5.7 ± 3.1 | +10.1 ± 2.8 / +8.1 ± 2.9 | −0.8 ± 0.5 / −0.8 ± 0.8 | −0.4 ± 1.7 / −1.2 ± 2.4 | +16.9 ± 3.8 / +13.2 ± 5.7 | +6.0 ± 5.8 / +5.9 ± 5.3 | 1.07 / 1.08 |
| 588 save_5 (135 k), training's | +5.1 ± 1.8 / +4.2 ± 2.3 | +5.3 ± 1.9 / +2.7 ± 2.4 | −0.1 ± 0.3 / −0.6 ± 0.4 | −0.1 ± 1.3 / +1.9 ± 1.6 | +8.5 ± 2.3 / +7.5 ± 3.1 | — | 1.06 / 1.13 |

Entropy bonus at save_1 (`alpha_fire` 6.67e-4): −0.14 per armed decision at every angle. Armed decisions within
5° of the best target: 0.30 / 0.31 of the armed decisions at save_0 under the training's spawn, 0.51 / 0.46 at
save_1. One cell reads against the rest: save_1, side 1000, 20° or more off, −12.5 ± 5.1, its events' part
−7.7 ± 2.5; the same cell is +1.7 ± 4.5 at side 550 and +5.9 ± 5.3 at save_2.

## The head's own step and the split of the rise, sides 550 / 1000

| save | mean armed logit's rise since save_0 | head's weights | bias | cell's output under the first head | \|w\| | common share of the cell's output | step × 1000 on the on-axis mean logit, all armed rows | on the off-axis one | of which the rows within 5° (off-axis logit) | the rows 20° or more off |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | — | — | 0 | — | 0.010 | 0.32 / 0.32 | +160 ± 33 / +51 ± 32 | +171 ± 35 / +52 ± 36 | +123 ± 22 / +68 ± 21 | +14 ± 12 / −1 ± 14 |
| 1 (27 k) | +1.170 / +1.120 | +1.109 / +1.060 | +0.054 | +0.007 / +0.006 | 0.260 | 0.50 / 0.47 | +261 ± 107 / +188 ± 83 | +243 ± 100 / +184 ± 81 | +266 ± 88 / +187 ± 66 | +7 ± 13 / −37 ± 17 |
| 2 (54 k) | +1.286 / +1.054 | +1.207 / +0.976 | +0.069 | +0.010 / +0.009 | 0.329 | 0.38 / 0.41 | +259 ± 74 / +119 ± 72 | +230 ± 67 / +71 ± 68 | +250 ± 60 / +97 ± 55 | +15 ± 13 / +22 ± 17 |
| 5 (135 k) | +2.415 / +1.951 | +2.314 / +1.852 | +0.090 | +0.012 / +0.010 | 0.441 | 0.56 / 0.47 | +216 ± 69 / +123 ± 81 | +188 ± 61 / +115 ± 69 | +202 ± 56 / +136 ± 61 | +4 ± 11 / +2 ± 16 |

The angle's own part of the logit, on axis / 20° or more off: +0.021 / −0.017 and +0.007 / −0.026 at save_1,
+0.092 / −0.030 and +0.101 / −0.086 at save_2, +0.128 / −0.220 and +0.236 / −0.346 at save_5. Known answer of the
rebuilt logit: 5.6e-7 to 6.5e-7 on every export.

## Not measured

Why the cell's output is the same on every armed decision at birth; the slow rise of 582 (0.51 / 0.56 at 27 /
54 k, 0.65–0.67 at 135 k with hits at the random floor: its early exports hold 4 episodes, push over all armed
decisions −8.1 ± 11.2 to +25.5 ± 11.8) and of 589 (0.12 → 0.67 by 81 k with no shot paid at save_3); a push that
predicts 582's rise is about +1.2, 15 times the episodes of a 64-episode export to read at 2 se.
