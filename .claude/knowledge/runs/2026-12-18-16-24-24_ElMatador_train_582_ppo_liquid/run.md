# train_582_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-18 16:24:24 |
| commit at launch | `952d78a9` — feat(agent): default to 32 training tanks on the game's sides |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_582_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-18 17:40, at 26 k index (`../../comparisons/2026-12-18_581_vs_582.md`): no kill; hit 0.0059 → 0.0054 flat over
  0–27 k (581: 0.0020 → 0.0006; 580: 0.070 → 0.197); r_hit −22 %; miss 75–78 m flat (581: 117–123 m); 20.4 k index/h,
  654 k tank-steps/h. Gap over 581 (0.5 point) under the noise floor and consistent with target density alone.
- 2026-12-18 17:52, hit signal (`probes/hit_signal.md`): random policy 0.031–0.070 hits per tank-episode, hit / landed
  0.004–0.010 = the CSV level, so the gap over 581 is density; save_1 16 / 3 hits against save_0 9 / 4 (sides
  550 / 1000), within Poisson noise; landed shells kept (955–960, 581 save_1: 151–168).
- 2026-12-18 19:13, save_2 probe (`probes/hit_signal.md`): hits at the random floor (11 / 1 at sides 550 / 1000
  against save_0's 9 / 4), canon σ 0.30 → 0.16, reserve emptied by 2.7 s; CSV to 56 k: hit 0.0053–0.0070, kill 0,
  Hc 0.10 → −0.33. No learning to hit by 54 k.
- 2026-12-18 20:39, save_3 probe (`probes/hit_signal.md`): side 550 34 hits vs save_0's 9 (z ≈ 3.8), shots within 5°
  0.40; side 1000 3 vs 4. CSV to 84 k: hit flat 0.006, first kill at 63–72 k, dry 0.52 → 0.67, Hc −0.60.
- 2026-12-18 21:54, save_4 probe (`probes/hit_signal.md`): side 550 40 hits (save_3 34, save_0 9), side 1000 3 (save_0
  4); canon σ 0.08, Hc −0.94. Rule written before: continue, review at save_5.
- 2026-12-18 23:17, stopped by the developer at 136 k (last save_5, 23:14, not probed). CSV to 136 k: hit 0.006,
  kill ≤ 0.008, Hc −1.04 (target −1), episodes 5.8–6.2 s with every tank dry by ≈ 2.6 s.
- 2026-12-19 01:02, fire blocked beyond 100 m (`probes/approach_fire_blocked.md`): save_4 drives toward the nearest
  enemy no more than save_0 (cos > 0.7: 0.27 vs 0.25 / 0.27 vs 0.27); every tank nearly still (median 0.9–1.3 m/s).
- 2026-12-21, [measured] (`probes/save_0_laid_drawn.md`): on save_0, 32 tanks, 32 episodes per cell, the born-laid spawn (`reset_laid`, drawn offsets) gives 0.561 ± 0.034 / 0.265 ± 0.019 hits per tank-episode at sides 550 / 1000 against 0.109 ± 0.015 / 0.017 ± 0.004 north-facing (12 and 13 se): the premise of the born-laid spawn holds on a fresh network; guns within 3° of the nearest enemy at decision 0 score 0.5–1.1, the others 0.05–0.26. `ev=869578f9 on=physics,action,episode,network,distribution,probe`
- 2026-12-21 18:14, [measured] (`../2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/probes/saves_3_5_built.md`): at 32 episodes per cell, saves 3 / 4 / 5 stay at save_0's level under the north-facing spawn: side 1000 0.022 / 0.031 / 0.020 hits per tank-episode against 0.017 ± 0.004, side 550 0.131 / 0.150 / 0.132 against 0.109 ± 0.015 (0.9 / 1.5 / 0.9 se). The hit growth read at side 550 on 4 episodes (save_3 34 hits, save_4 40, against save_0's 9) is not found: 17 and 19 of those hits came from one episode each. `ev=869578f9 on=physics,action,episode,network,distribution,probe`
- 2026-12-23 19:05, [measured] (`probes/save_3_trigger_slow_rise.md`), save_3 (81 k) on 2048 episodes per side under the game's spawn, sides 550 / 1000, rule per source written before the launch: the slow rise of the trigger with guns north (armed fire probability 0.50 → 0.59 → 0.66 at saves 0 / 3 / 5) is pushed by the hit pay of the shots within 5° of the best target, events' part of the push × 1000 over all armed decisions +2.95 ± 0.40 / +1.07 ± 0.30, within 5° +15.96 ± 1.15 / +3.75 ± 0.57 (hit per shell there 0.056 / 0.011); refuted as lifters: the aim help with the cut payment (+0.12 ± 0.50 / +0.09 ± 0.54), the critic (+0.05 ± 0.41 / −0.63 ± 0.39), the other heads' lessons through the cell (of the mean armed logit's +0.665 from save_0 to save_5, side 550, the head's weights carry +0.641, the cell's output under the first head −0.001). The shot 20° or more off is neither paid nor charged (−0.10 ± 0.55 / −0.73 ± 0.64); at side 550 the shot 5–10° off is pushed down by the events (−5.47 ± 0.96). Whole push over all armed decisions +3.14 ± 0.50 / +0.50 ± 0.47 (side 1000 not resolved). Not measured: 589. `ev=869578f9 on=reward,episode,loss,network,hyperparams,distribution,probe chk=195287fc`
