# train_570_ppo_liquid — probe save_56 vs save_36, side 500

- Run 570 (ppo_liquid), save_56 ≈ 1513 k (bins 0–4 open since 1371 k), save_36 ≈ 985 k (bins 0–3).
- Binary `build/arenai_agent/arenai_agent_probe` at `3f813b7e` (same as s36's probe); run code `37d5f521`; inference diff = clang-format reformat only ⟹ `--force`, compatible.
- Side 500, 4 episodes, stochastic, 32 tanks, economy 10 / 2 / 30 from config; GPU shared with training 570; 2026-12-08 07:57–08:01. Requested by the developer (« lance la sonde … sur la dernière save »).

| measure | s19 | s36 | s56 |
|---|---|---|---|
| gun elevation armed, absolute (°, median) | −1.94 | **−1.77** | −2.30 |
| gun elevation armed, relative (°, median) | −0.83 | **+0.43** | −0.48 |
| share armed < −3° relative | 0.40 | **0.34** | 0.40 |
| σ canon_y p50 | 0.176 | 0.134 | 0.108 |
| σ canon_x p50 | 0.179 | 0.103 | 0.077 |
| σ throttle (dir_y) p50, armed | 0.146 | 0.083 | 0.098 |
| turret<5° | 0.536 | 0.567 | **0.606** |
| hit/shell | 0.344 | 0.374 | 0.383 |
| trigger ratio / p_al / p_off | 14.2 / 0.708 / 0.050 | 15.3 / 0.697 / 0.046 | **27.8** / 0.636 / **0.023** |
| first empty reserve (s, median) / %emptied | 11.4 / 0.695 | **14.2** / 0.672 | 10.4 / **0.609** |
| shots/tank/s | 0.543 | 0.571 | 0.309 |
| median target distance (m) | 116.8 | 174.8 | 150.4 |

Aligned & close n 63 (s56): the ratio is noise; off-axis p 0.023 on n 6153 is solid.

## Reading
- Established: σ narrowing continues on gun elevation (0.134 → 0.108) and turret yaw (0.103 → 0.077) — matches `alpha_canon_y` / `alpha_canon_x` rising in the CSV. μ canon_y mean +0.047 (centred).
- Established: off-axis trigger halved (0.046 → 0.023), shots/s ≈ ÷1.8 — the CSV shell-saving trend (fire 0.45 → 0.25).
- Within noise (4 episodes): stochastic armed elevation (−2.3° vs −1.8°), turret<5°, hit/shell, reserve timing.
- The game match (deterministic) shows « canon bas » that this stochastic probe does not: see [match](../matches/save_56.md). A `--deterministic` probe would isolate μ elevation.
