# train_557_ppo_liquid save_21 — probe (2026-11-29 18:09)

save_21 = 567 k, D 1000. Binary `../arenai_wt_557/build/arenai_agent/arenai_agent_probe` (built 2026-11-29 01:27,
no inference diff with the run's code `25164f86`). Sides 550 / 1000, 4 episodes, stochastic, GPU shared with a
running training. Train rules only (M7). Purpose: reference for 558's trigger collapse (558 note
`probes/trigger_collapse_cause.md` cut 11).

| side 550 / 1000 | s14 | s21 |
|---|---|---|
| p_fire aligned < 5° & < 40 m | 0.824 / 0.841 | **0.926 / 0.916** |
| p_fire off-axis ≥ 20° | **0.052 / 0.033** | 0.075 / 0.047 |
| ratio | 16.0 / 25.3 | 12.4 / 19.3 |
| hit / shell | 0.278 / 0.172 | 0.256 / 0.193 |
| turret < 5° | 0.138 / 0.104 | **0.153 / 0.131** |
| shots / tank / s | 0.79 / 0.38 | 1.04 / 0.62 |
| 1st empty reserve median (s) | **11.4 / 19.3** | 8.8 / 10.2 |
| share of tank-episodes emptied | **0.52 / 0.70** | 0.56 / 0.73 |
| σ canon x / y (p50) | 0.185-0.203 / 0.078-0.086 | 0.107-0.140 / 0.135-0.153 |

Facts: the trigger does not close between s14 and s21 (it opens further, off-axis level up too); the reserve empties
sooner (10 s at side 1000). Game not measured at s21.
