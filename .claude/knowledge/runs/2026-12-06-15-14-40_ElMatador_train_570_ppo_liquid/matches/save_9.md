# Run 570, save_9 — game match vs 568 save_13 and 567 save_32

| field | value |
|---|---|
| save | save_9 (≈ 243 k), frontier bin 1 (334–445) |
| binary | `build/arenai_agent/arenai_agent_match` at `66b53bac`, no inference/model diff vs `37d5f521`; references played at `e79a8768` (diff to `66b53bac` training-only) |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 570; 2026-12-06 23:42 – 2026-12-07 00:04 |
| references | 568 save_13 (requested by the developer), 567 save_32 (best labelled) |
| requested by | the developer (« lance un match de save_9 contre 568 s13 ») |

Mean ± sd over 8 matches. Bold = best per row.

| criterion / metric | side | 570 s9 | 568 s13 | 567 s32 |
|---|---|---|---|---|
| armed < 5° of a target | 1000 | 0.22 ± 0.10 | **0.34 ± 0.14** | 0.15 ± 0.04 |
| | 500 | 0.34 ± 0.10 | **0.48 ± 0.14** | 0.39 ± 0.13 |
| alive dry at 10 s | 1000 | **0.20 ± 0.09** | 0.85 ± 0.09 | 0.32 ± 0.14 |
| | 500 | **0.37 ± 0.14** | 0.77 ± 0.08 | 0.42 ± 0.08 |
| alive dry at 30 s | 1000 | **0.43 ± 0.10** | 0.88 ± 0.03 | 0.62 ± 0.05 |
| | 500 | **0.63 ± 0.09** | 0.90 ± 0.08 | 0.84 ± 0.10 |
| time alive dry | 1000 | 0.61 ± 0.09 | 0.78 ± 0.10 | 0.79 ± 0.04 |
| | 500 | 0.76 ± 0.05 | 0.68 ± 0.17 | **0.67 ± 0.10** |
| matches ending all_dry | 1000 / 500 | **0 / 1 of 8** | 7 / 7 | 1 / 6 |
| player killed | 1000 | 0.50 | 0.38 | 0.50 |
| | 500 | 0.50 | **0.75** | 0.62 |
| hits / tank | 1000 | 1.67 ± 1.15 | 0.84 ± 0.54 | 1.69 ± 1.43 |
| | 500 | 4.68 ± 1.49 | 6.12 ± 1.21 | **6.28 ± 1.54** |
| kills / tank | 1000 | **0.13 ± 0.10** | 0.05 ± 0.06 | 0.09 ± 0.09 |
| | 500 | 0.23 ± 0.09 | **0.36 ± 0.09** | 0.30 ± 0.10 |
| hit / shell | 1000 | **0.14 ± 0.07** | 0.07 ± 0.05 | 0.12 ± 0.09 |
| | 500 | 0.25 ± 0.06 | **0.29 ± 0.03** | **0.29 ± 0.04** |
| gun armed (°, median) / armed < −5° | 1000 | −0.9 / 0.19 | **0.5 / 0.05** | −2.0 / 0.25 |
| | 500 | 0.1 / 0.14 | −0.5 / **0.05** | −0.8 / 0.14 |
| sweep one-direction / \|turret command\| | 1000 | 0.56 / 0.08 | 0.57 / 0.18 | 0.66 / 0.17 |
| | 500 | 0.55 / 0.12 | 0.56 / 0.20 | 0.63 / 0.17 |

## Worse first
- Side 500 (game default): combat below both references — kills/tank 0.23 vs 0.36 (568 s13, beyond both sds) and 0.30 (within sd); hits/tank 4.68 vs 6.12 / 6.28 (≈ 1 sd); finds targets less (armed < 5° 0.34 vs 0.48); kills the player less (0.50 vs 0.75 / 0.62).
- Time alive dry at 500 0.76 vs 0.67–0.68: matches last 275 s vs 78–111 s, so the share of living time spent dry is higher even though fewer tanks are dry early.
- Gun dips when dry at 500 (−2.6° vs +0.4 / −0.8°).

## Better
- « Reste dangereux » early: dry at 10 s 0.20 / 0.37 and at 30 s 0.43 / 0.63 vs 568 s13 0.85–0.90 and 567 s32 0.32–0.84 — the 568 dump is gone; matches almost never end all_dry (1 / 16 vs 14 / 16 and 7 / 16).
- Side 1000: hits/tank and kills ≈ 567 s32, above 568 s13 (within sds for kills).
- No sweep (0.55–0.56), slow turret (|command| 0.08–0.12, below both).

## Prediction
Not better than 567 s32 or 568 s13 at side 500 on combat; better than 568 s13 on keeping its reserve, close to 567 s32 at 10 s and better at 30 s. A sparing, slower, less lethal agent: predicted not better than 567 s32 overall. One seed.

## Labels check
567 s32 label (« vise et touche de loin… je me fais tuer à chaque fois », « vide sa réserve très vite ») matches its row: player killed 0.62, dry at 30 s 0.84. No label contradicts the reading.
