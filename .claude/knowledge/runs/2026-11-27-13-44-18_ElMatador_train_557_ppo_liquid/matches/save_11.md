# 557 save_11 — game-rule match vs 556 save_11, same index (2026-11-27)

Run 557 (`617269ca`, hatched wrecks, twin of 556), save_11 ≈ 303 k, D 700. Binary `build/arenai_agent/arenai_agent_match`
at `c6177f2a` (no inference/model/view change up to `25164f86`). Reference 556 save_11 (same index, D 700) played with its
own binary built at `5367a45e` (`outputs/train_556_ppo_liquid/match_bin`, no hatching). 8 matches, seeds 0-7, sides 1000 / 500.
One seed per run. P4 decision point is 648 k: this is an early reading, not the P4 verdict.

| measure (side 1000 / 500) | 557 s11 | 556 s11 |
|---|---|---|
| armed within 5° of a target | 0.04 / 0.05 | **0.14** / **0.15** |
| alive dry at 10 s | **0.14** / **0.20** | 0.20 / 0.31 |
| alive dry at 30 s | **0.17** / **0.32** | 0.28 / 0.48 |
| time alive dry | **0.23** / **0.40** | 0.47 / 0.69 |
| armed at end / tanks | **0.55** / **0.34** | 0.30 / 0.14 |
| shells fired / tank | 7.5 / 12.8 | 10.5 / 13.5 |
| touches / tank | 1.78 / **4.45** | **1.93** / 3.09 |
| kills / tank | 0.16 / **0.38** | **0.17** / 0.27 |
| hit / shell | **0.23** / **0.34** | 0.18 / 0.23 |
| tanks without a hit | 0.83 / 0.59 | **0.77** / **0.56** |
| armed gun < −5° | 0.81 / 0.80 | **0.20** / **0.19** |
| armed gun elevation, median (°) | −15.3 / −14.2 | **−1.2** / **−1.3** |

## Worse than the reference

- **Finds**: armed time within 5° of a target 0.04-0.05 vs 0.14-0.15 (sd 0.01-0.03), first target < 5° at side 1000
  7.4 ± 8.2 s vs 1.7 s.
- **Hold**: gun pointed down, armed < −5° 0.80 vs 0.20, median −15° vs −1°. 556 itself swings on this (s11 −1°, s17 −11°):
  gun elevation is unstable across saves in this formulation, not attributable to hatching.

## Better

- **Stays dangerous**: time alive dry 0.23 / 0.40 vs 0.47 / 0.69 (beyond sd both sides); dry at 10 s 0.14 / 0.20 vs
  0.20 / 0.31 (within sd). Fewer shells (7.5 vs 10.5 at side 1000), partly because it aligns less.
- **Hits**: hit/shell 0.34 vs 0.23 at side 500 (beyond sd); kills/tank 0.38 vs 0.27 (≈ 1 sd).

Prediction: not judgeable yet — reserve held better, but the tanks look less often at a target and the gun hangs low.
P4 criterion (dry at 10 s ≤ 0.10) not met at 303 k. Wreck-trigger probe not run (needs the wreck export binary).
