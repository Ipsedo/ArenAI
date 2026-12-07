# Run 570, save_19 — game match vs 570 save_9 and 567 save_32

| field | value |
|---|---|
| save | save_19 (≈ 513 k), bins 0–2 open, teacher on bin 0 (p 0.6–0.7, side ≈ 290) |
| binary | `build/arenai_agent/arenai_agent_match` at `66b53bac` (same as s9), no inference/model diff vs `37d5f521` |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 570; 2026-12-07 06:49 – 07:13 |
| references | 570 save_9 (previous match of this run), 567 save_32 (best labelled) |
| requested by | the developer (« Oui, lance le match ») |

Mean ± sd over 8 matches. Bold = best per row (only when the gap exceeds both sds).

| criterion / metric | side | 570 s19 | 570 s9 | 567 s32 |
|---|---|---|---|---|
| armed < 5° of a target | 1000 | 0.24 ± 0.13 | 0.22 ± 0.10 | 0.16 ± 0.04 |
| | 500 | 0.33 ± 0.14 | 0.34 ± 0.10 | 0.35 ± 0.14 |
| alive dry at 10 s | 1000 | 0.24 ± 0.10 | 0.20 ± 0.09 | 0.33 ± 0.13 |
| | 500 | 0.31 ± 0.09 | 0.37 ± 0.14 | 0.44 ± 0.11 |
| alive dry at 30 s | 1000 | **0.43 ± 0.19** | **0.43 ± 0.10** | 0.67 ± 0.10 |
| | 500 | 0.61 ± 0.15 | 0.63 ± 0.09 | 0.77 ± 0.18 |
| alive dry at 60 s | 500 | **0.64 ± 0.11** | 0.73 ± 0.10 | 0.84 ± 0.12 |
| matches ending all_dry | 1000 / 500 | 1 / 1 of 8 | 0 / 1 | 2 / 4 |
| player killed | 1000 | 0.38 | 0.50 | 0.50 |
| | 500 | 0.75 | 0.50 | 0.62 |
| player impacts | 500 | 17.0 ± 8.8 | 8.9 ± 9.5 | 14.5 ± 9.2 |
| hits / tank | 1000 | 1.15 ± 0.83 | 1.67 ± 1.15 | 1.62 ± 0.79 |
| | 500 | 6.76 ± 1.32 | 4.68 ± 1.49 | 6.48 ± 2.43 |
| kills / tank | 1000 | 0.09 ± 0.09 | 0.13 ± 0.10 | 0.11 ± 0.06 |
| | 500 | 0.39 ± 0.12 | 0.23 ± 0.09 | 0.38 ± 0.15 |
| hit / shell | 500 | 0.32 ± 0.02 | 0.25 ± 0.06 | 0.30 ± 0.06 |
| tanks without a hit | 500 | 0.34 ± 0.06 | 0.48 ± 0.11 | 0.44 ± 0.12 |
| gun elevation armed (°) | 500 | −0.17 ± 1.04 | 0.08 ± 1.36 | −1.72 ± 1.22 |
| sweep one-direction share | 500 | 0.55 ± 0.01 | 0.55 ± 0.02 | — |
| turret \|command\| median | 500 | 0.13 ± 0.02 | 0.12 ± 0.03 | — |

## Worse first
- Side 1000: hits / tank 1.15 vs 1.67 (s9) / 1.62 (567 s32), first target < 5° 2.2 s vs 1.7 s — within sds. Far-side combat is flat across all three (kills 0.09–0.13, 82–84 % tanks without a hit).
- Nothing worse than either reference beyond sds.

## Better
- vs s9, side 500: kills / tank 0.39 vs 0.23, hits / tank 6.76 vs 4.68, hit / shell 0.32 vs 0.25, tanks without a hit 0.34 vs 0.48 — all beyond both sds. Reserve kept as s9.
- vs 567 s32, side 500: combat equal (kills 0.39 vs 0.38, hits 6.76 vs 6.48), reserve held longer (dry at 60 s 0.64 vs 0.84, beyond sds; all_dry ends 1 vs 4). Side 1000: dry at 30 s 0.43 vs 0.67 beyond sds.
- Gun level (−0.2° armed), no sweep (0.55 = random), turret slightly faster than s9.

## Prediction of the developer's verdict
Better than 570 s9 at side 500 (game default). Against 567 s32 (« je me fais tuer à chaque fois », « vide sa réserve très vite »): same kill power, kills the player as often or more (0.75 vs 0.62, within sd), and keeps its reserve longer — predicted at least as good, better on reserve. One seed. Side 1000 unchanged: the bin-0 gain of the training (hit 0.34 → 0.44) transfers to side 500, not to 1000.

## Labels check
Only labelled checkpoint in the comparison: 567 s32 (positive on aim and danger to the player, negative on reserve). The reading agrees: 567 s32 has the worst reserve of the three and kills the player at 0.50 / 0.62.
