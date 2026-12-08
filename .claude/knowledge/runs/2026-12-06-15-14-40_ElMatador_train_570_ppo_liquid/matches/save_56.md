# Run 570, save_56 — game match vs 570 save_36 / save_19 and 567 save_32

| field | value |
|---|---|
| save | save_56 (≈ 1513 k), bins 0–4 open |
| binary | `build/arenai_agent/arenai_agent_match` at `3f813b7e` (same as s36's match); clang-format-only diff vs `37d5f521` |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 570; 2026-12-08 08:01–08:24 |
| references | 570 s36 / s19 (best of 570), 567 s32; exports reused |
| requested by | the developer (« lance … le match sur la dernière save ») |

Mean ± sd over 8 matches. Bold = best per row only when the gap exceeds both sds (s56 vs s36).

| criterion | side 1000 s56 | side 1000 s36 | side 500 s56 | side 500 s36 |
|---|---|---|---|---|
| armed within < 5° of a target | 0.16 ± 0.08 | **0.29 ± 0.07** | 0.21 ± 0.12 | 0.25 ± 0.12 |
| 1st target < 5° (s) | 2.14 ± 0.99 | 3.41 ± 1.63 | 1.68 ± 0.84 | 1.87 ± 0.34 |
| alive dry at 10 s | 0.14 ± 0.07 | 0.12 ± 0.09 | 0.27 ± 0.11 | 0.17 ± 0.12 |
| alive dry at 30 s | 0.38 ± 0.14 | 0.40 ± 0.10 | 0.48 ± 0.11 | 0.51 ± 0.11 |
| all_dry ends | 1 / 8 | 0 / 8 | 0 / 8 | 3 / 8 |
| player killed | 0.38 | 0.25 | 0.75 | 0.75 |
| hits / tank | **2.96 ± 1.27** | 1.52 ± 0.81 | 7.57 ± 2.31 | 7.27 ± 1.52 |
| kills / tank | **0.20 ± 0.08** | 0.07 ± 0.07 | 0.46 ± 0.19 | 0.42 ± 0.08 |
| hit / shell | **0.21 ± 0.06** | 0.14 ± 0.05 | 0.33 ± 0.05 | 0.33 ± 0.03 |
| tanks without a hit | **0.70 ± 0.11** | 0.82 ± 0.08 | 0.29 ± 0.08 | 0.34 ± 0.10 |
| gun elevation armed (°, median) | −6.42 ± 6.84 | −1.49 ± 1.14 | −6.09 ± 9.28 | −1.00 ± 1.22 |
| armed gun < −5° | 0.44 ± 0.13 | **0.14 ± 0.09** | 0.38 ± 0.17 | **0.12 ± 0.08** |
| sweep one-direction share | 0.57 | 0.54 | 0.55 | 0.54 |

Per-match armed elevation (same seeds), s36 → s56: side 1000 lower in 8 / 8 (worst −22.6°), side 500 lower in 6 / 8 (worst −28.5°).

## Worse first
- **« Canon bas » is back in game**: armed gun < −5° 0.44 / 0.38 vs 0.14 / 0.12, beyond sds, lower on paired seeds 14 / 16. The stochastic probe does not see it (−2.3° vs −1.8°) ⟹ deterministic μ elevation, not σ.
- Side 1000: less armed time on target (0.16 vs 0.29, beyond sds).
- Side 500: dry at 10 s 0.27 vs 0.17 — within sds.

## Better
- Side 1000 combat, first gain of the lineage beyond sds: kills/tank 0.20 vs 0.07, hits/tank 2.96 vs 1.52, hit/shell 0.21 vs 0.14, tanks without a hit 0.70 vs 0.82 (one seed). Coincides with bin 4 (side ≈ 790–1050) open since 1371 k.
- Side 500 combat = s36 (kills 0.46 vs 0.42 within sds).

## Prediction
Mixed: better at long range, but the low gun the developer flagged on 567 / 561 is visible ⟹ predicted not preferred over s36 if the developer weighs the visible hold; better if long-range combat dominates. Label check: s36 label (« l'utilise mais que de près ») not contradicted.
