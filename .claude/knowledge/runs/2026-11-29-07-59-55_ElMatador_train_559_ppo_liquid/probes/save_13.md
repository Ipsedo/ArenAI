# train_559_ppo_liquid save_13 — probe (2026-11-29 13:52)

save_13 ≈ 351 k, D 800. Binary `build/arenai_agent/arenai_agent_probe` 03:38: the script dates it to `b7c61e8f` and flags a liquid_actor diff, but `liquid_actor.cpp` mtime = object mtime = 03:38, `make` up to date, tree clean, `drive_liquid` present in `libarenai_agent.so` ⟹ the binary holds the `e18fb09c` code (split cell was uncommitted at build time); launched with `--force`. Sides 550/1000, 4 episodes, stochastic, GPU shared with the running 559 training.

Decision rule (written in `analysis.md` before the probe): split protects the drive ⟹ σ dir_y ≥ 0.09; no protection ⟹ σ dir_y on 558's trajectory.

## Drive (side 1000, median over all decisions; 557/558 from 558 `probes/trigger_collapse_cause.md` cut 8)
| | 557 s14 | 558 s11 (297 k) | 558 s14 (378 k) | 559 s13 (351 k) |
|---|---|---|---|---|
| σ dir_x | 0.137 | 0.366 | 0.386 | 0.165 |
| σ dir_y | **0.267** | 0.094 | 0.048 | 0.073 (side 550: 0.061) |
| μ dir_y | **+0.08** | −0.05 | −0.02 | −0.006 |

Verdict: **no protection** — σ dir_y 0.073 lies on 558's s11→s14 line (linear interpolation at 351 k ≈ 0.063), μ dir_y ≈ 0 (557 drives forward), CSV α_dir_y ×9 vs 558 at equal index. The throttle collapse does not come from drive/aim interference inside the actor liquid cell. Consistent with 558's drive-cut replay (σ dir_y recovers only when the drive gradient is cut from the shared encoders, which 559 still feeds). Only σ dir_x changes (0.165 vs 0.37-0.39, back to 557's level).

## Trigger and aim (side 550 / 1000) vs 558 s14
| | 558 s14 | 559 s13 |
|---|---|---|
| p_al (< 5° & < 40 m) | **0.63 / 0.56** | 0.37 / 0.40 (n 503 / 407) |
| p_off (≥ 20°) | **0.017 / 0.010** | 0.042 / 0.035 |
| ratio | **36 / 55** | 8.8 / 11.1 |
| deterministic aligned | **0.42 / 0.17** | 0.25 / 0.12 |
| hit / shell | **0.27 / 0.24** | 0.225 / 0.182 |
| turret < 5° | 0.23 / 0.17 | **0.28 / 0.22** |
| 1st empty reserve median (s) | 7.4 / 10.8 | **12.1 / 17.9** |
| shots / tank / s | 0.81 / 0.36 | 0.91 / 0.52 |

Trigger less selective (p_off ×2.5-3.5, p_al −0.2), shells less efficient; aim slightly better; reserve lasts longer. 74-84 % of tank-episodes still empty the reserve. One save, one comparison point: trigger difference beyond noise on p_off (n 26-42 k), p_al counts ~400-500 (borderline).

## Next
- Game match s13 vs 558 s14 (M7) only if the developer wants a verdict before s21.
- Probe s21 (≈ 567 k): does p_al collapse as in 558 (0.19)?
