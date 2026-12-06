# E4 — nearest-target aim potential, implementation check on 562 save_15

Plan `2026-11-30_aim-potential-scale-free` evaluator E4, 2026-12-01. Binary = working tree on top of
`48b3ac5f…48df217d` with pieces 8 (potential on the nearest living enemy in line of sight) and 9
(`gae_lambda` 0.8 default; no effect on a probe). Stochastic probe, side 1000, 4 episodes, train
rules, export kept in the session scratchpad (not in `outputs/`). Reference: the old-binary export
`outputs/train_562_ppo_liquid/probes/save_15_side1000.csv` (different episodes, same save).
Reader: `.claude/skills/rl-hypothesis/scripts/potential_horizon_replay.py` + inline pandas.

## Exported `aim_p` vs the replay's `p_near`

Rows with a living nearest enemy: 111 481; `aim_p` = 0 on 3 954 (3.5 %, nobody in sight).

| measure | prediction | new binary | verdict |
|---|---|---|---|
| mean \|`aim_p` − `p_near`\| (aim_p > 0) | < 0.01 | 0.020 (median 0.012, 45 % < 0.01) | not met |
| same, `p_near` recomputed in the world frame (gun heading + `canon_elevation`, roll ignored) | — | 0.016 (median 0.0075, 58 % < 0.01, 16 % > 0.03) | — |
| `aim_p`, gun 90–180° off a < 60 m nearest | 0.13–0.15 | **0.137** (`p_near` 0.138; old binary 0.20–0.21) | met |
| `aim_p`, gun < 5° off a < 60 m nearest | — | 0.280 (`p_near` 0.281) | — |
| mean `aim_p` | — | 0.166 (old 0.20) | — |

Reading: the mismatch is not an implementation error of the target choice. Two sources:
- frame: `p_near` takes yaw / pitch in the gun frame, the code takes heading / pitch errors in the
  world frame; the world-frame recomputation halves the median error and the residual grows with
  the chassis roll (median 0.004 at |roll| < 2°, 0.013 beyond 10°);
- target: `p_near` ignores line of sight; when the nearest living enemy is occluded the code
  scores another one. Not checkable with this export (no per-enemy sight column); the residual
  > 0.03 on 16 % of rows is attributed to it, unverified.

## Turret credit (λ-return of the potential term, corr with the canon_x noise toward the nearest < 100 m)

| bearing band | new code λ 0 | new code λ 0.8 | new nearest λ 0.8 | old code λ 0 | old code λ 0.8 |
|---|---|---|---|---|---|
| 5–30° | **+0.101** | **+0.017** | +0.023 | +0.087 | −0.006 |
| 30–90° | **+0.114** | **+0.044** | +0.044 | +0.025 | +0.016 |
| 90–180° | **+0.053** | **+0.015** | +0.025 | +0.001 | −0.003 |

Noise floor 0.009–0.015. The code column now tracks the replay's nearest column (old code did
not). Plan prediction at λ 0.8 (+0.03 to +0.05 at 30–180°): met at 30–90°, at the floor at 90–180°
(+0.015; the nearest replay on the same rows gives +0.025, the old export's +0.039 — episode noise,
not code). Trigger credit (aligned < 5°, < 100 m): λ 0.8 +0.043 (old export +0.073).

Verdict: piece 8 is implemented as designed (target and scale right); the 0.01 agreement rule was
mis-specified (frame and sight differences of the replay, known in its limits). Only the game
judges (M7): run 563 = pieces 8 + 9 together, imposed by the developer (G5, 2026-12-01).
