# Run 568, save_13 — game match vs 568 save_11 and 567 save_32

| field | value |
|---|---|
| save | save_13 (351 k), frontier bin 2 (445–594) |
| binary | `build/arenai_agent/arenai_agent_match` at `e79a8768`, no inference/model diff vs `801b4d17` |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 568; 2026-12-05 23:35–23:43 |
| reference | 567 save_32 (best labelled), `outputs/train_567_ppo_liquid/matches/rec/save_32_side*`; previous save 568 s11 ([match](save_11.md)) |
| requested by | the developer (« lance un game-match sur la dernière save »), after CSV ep 24 → 28 s over 340–371 k |

Mean ± sd over matches (n). Bold = best per row (no bold when no obvious direction).

| criterion | metric | 568 s13 1000 | 568 s11 1000 | 567 s32 1000 | 568 s13 500 | 568 s11 500 | 567 s32 500 |
|---|---|---|---|---|---|---|---|
| reste dangereux | alive dry at 10 s | 0.85 ± 0.09 | 0.84 ± 0.09 | **0.32 ± 0.14** | 0.77 ± 0.08 | 0.94 ± 0.07 | **0.42 ± 0.08** |
| | alive dry at 30 s | 0.88 ± 0.03 (5) | 0.91 (3) | **0.62 ± 0.05** | 0.90 ± 0.08 (4) | 0.92 (1) | **0.84 ± 0.10** |
| | matches ending all_dry | 7/8 | 7/8 | **1/8** | 7/8 | 8/8 | **6/8** |
| | match duration (s) | 103 ± 120 | 65 ± 102 | **287 ± 36** | 78 ± 102 | 33 ± 58 | **111 ± 118** |
| trouve | armed within < 5° of a target | **0.34 ± 0.14** | **0.34 ± 0.16** | 0.15 ± 0.04 | 0.48 ± 0.14 | **0.51 ± 0.15** | 0.39 ± 0.13 |
| | 1st target < 5° (s) | 1.45 | **1.34** | 1.74 | **1.12** | 1.16 | 1.28 |
| touche le joueur | impacts received | 5.5 ± 7.7 | 4.5 ± 6.2 | **10.8 ± 10.6** | 12.1 ± 7.9 | **13.8 ± 6.7** | 13.1 ± 9.4 |
| | player killed | 0.38 | 0.38 | **0.50** | 0.75 | **0.88** | 0.62 |
| | impact distance median (m) | 55 | 54 | **69** | **62** | 54 | **62** |
| touche / tue | hits / tank | 0.84 ± 0.54 | 0.62 ± 0.54 | **1.69 ± 1.43** | 6.12 ± 1.21 | 4.95 ± 0.96 | **6.28 ± 1.54** |
| | kills / tank | 0.05 | 0.03 | **0.09** | **0.36 ± 0.09** | 0.34 ± 0.09 | 0.30 ± 0.10 |
| | hit / shell | 0.07 ± 0.05 | 0.05 ± 0.04 | **0.12 ± 0.09** | **0.29 ± 0.03** | 0.27 ± 0.03 | **0.29 ± 0.04** |
| tenue | armed gun < −5° | **0.05** | 0.13 | 0.25 | **0.05** | 0.08 | 0.14 |
| | gun elevation armed (°) | +0.5 | −0.4 | −2.0 | −0.5 | −0.4 | −0.8 |
| balayage | one-direction share | **0.57** | 0.59 | 0.66 | **0.56** | 0.58 | 0.63 |
| | turret \|command\| median | 0.18 | 0.11 | 0.17 | 0.20 | 0.13 | 0.17 |

## Worse first

- **Still dumps its reserve**: dry at 10 s 0.85 / 0.77 vs 567 s32 0.32 / 0.42 (beyond sds), all_dry ends 7/8 at both
  sides ⟹ still worse than 567 s32 on « reste dangereux ».
- Side 1000 unchanged from s11 (dry at 10 s 0.85 vs 0.84; hits/tank 0.84 vs 0.62 within sds), below 567 s32 on hits
  (within sds).

## Better

- s13 vs s11 at side 500: dry at 10 s 0.94 → 0.77 (beyond both sds); hits/tank 4.95 → 6.12, shells/tank 18.1 → 21.0
  (≈ 1 sd); matches last longer (33 → 78 s, sds large). Combat at side 500 now ≈ 567 s32 (hits/tank 6.12 vs 6.28,
  hit/shell 0.29 = 0.29, kills 0.36 vs 0.30 within sds).
- Gun level (armed < −5° 0.05 vs 0.25 / 0.14 for 567 s32), no sweep (0.56–0.57); turret faster than s11 (0.18–0.20
  vs 0.11–0.13 command) without sweeping.

## Prediction of the developer's verdict

Same as s11 with a slightly longer fuse at side 500: aims fast and kills the player at side 500 (6/8), gun level, no
sweep, but the field still runs dry within 10–30 s — not better than 567 s32 because of the reserve. One seed;
trajectory on two saves only (s11, s13); the CSV ep rise (24 → 28 s) shows at side 500 only.

## Labels check

567 s32 read as before (dangerous, dries: dry at 30 s 0.62 / 0.84) — agrees with the developer's two sentences.
