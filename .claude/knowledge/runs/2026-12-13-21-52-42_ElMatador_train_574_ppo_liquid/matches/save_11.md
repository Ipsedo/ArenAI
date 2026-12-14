# Run 574, save_11 — game match vs 571 save_32 (and 574 save_9)

Binary `build/arenai_agent/arenai_agent_match` at `bae7df27` (reward-only diff). Sides 500 / 1000, 8 matches each, seeds 0–7, GPU shared with training 574, 2026-12-14 07:23–07:45. save_11 ≈ 297 k vs save_32 ≈ 864 k: unequal training; not the E4 decision.

| criterion | s11 / 500 | s9 / 500 | 571 s32 / 500 | s11 / 1000 | s9 / 1000 | 571 s32 / 1000 |
|---|---|---|---|---|---|---|
| player impacts received ↑ | 0.00 | 1.88 | **15.9** | 0.00 | 0.75 | **9.6** |
| player killed ↑ | 0 / 8 | 1 / 8 | **8 / 8** | 0 / 8 | 1 / 8 | **5 / 8** |
| kills / tank ↑ | 0.35 ± 0.05 | 0.25 ± 0.08 | **0.48** ± 0.14 | 0.07 ± 0.07 | 0.09 ± 0.07 | **0.14** ± 0.10 |
| hits / tank ↑ | 4.40 ± 0.75 | 3.74 | **6.34** ± 2.03 | 0.94 ± 0.63 | 1.17 | **1.95** ± 1.33 |
| armed within 5° of a target ↑ | 0.19 ± 0.05 | 0.15 | **0.25** ± 0.22 | 0.17 ± 0.11 | 0.09 | **0.18** ± 0.08 |
| alive dry at 10 s ↓ | **0.22** ± 0.13 | 0.47 | 0.37 ± 0.10 | **0.28** ± 0.18 | 0.36 | 0.37 ± 0.12 |
| alive dry at 30 s ↓ | **0.33** ± 0.14 | 0.79 | 0.60 ± 0.13 | **0.43** ± 0.17 | 0.60 | 0.51 ± 0.21 |
| alive dry at 60 s ↓ | **0.41** ± 0.14 | 0.82 | 0.65 ± 0.23 | **0.45** ± 0.17 | 0.77 | 0.62 ± 0.20 |
| armed at end / tanks ↑ | **0.27** ± 0.08 | 0.05 | 0.16 ± 0.10 | **0.34** ± 0.13 | 0.03 | 0.23 ± 0.13 |
| matches ending all dry ↓ | **0 / 8** | 4 / 8 | 1 / 8 | **0 / 8** | 5 / 8 | **0 / 8** |
| hit / shell ↑ | **0.33** ± 0.04 | 0.24 | **0.33** ± 0.06 | 0.11 ± 0.06 | 0.09 | **0.15** ± 0.08 |
| armed gun < −5° ↓ | **0.06** ± 0.06 | 0.50 | 0.30 ± 0.21 | **0.06** ± 0.09 | 0.46 | 0.40 ± 0.21 |

Worse first: **never fires at the idle player** — 0 impacts in 16 matches (571 s32: 15.9 / 9.6 per match, kills it 8 / 8 and 5 / 8); kills / tank and hits / tank lower (within 571's sds). Better: reserve held in deterministic play (side 500 dry at 30 s 0.33 vs 0.60, touching both sds; at 60 s 0.41 vs 0.65), no « canon bas » (0.06 vs 0.30 / 0.40), no all-dry end. s9 → s11 changed every reserve row beyond sds: the run moved within 54 k.

Open lead (unexplained, not established): an immobile tank is never shot — training tanks always move; s9 already 1.9 / 0.8 impacts.

Prediction: against the player, harmless — the developer would judge it worse than 571 s32 whatever its reserve. No game label.

## Idle player reading (2026-12-14, match exports, free)

Rows = alive tank-seconds with shells, gun within 5° of its best target. Fire share per row on the player vs on enemies:

| best target distance | 574 s11 player (n) | 574 s11 enemies | 571 s32 player (n) | 571 s32 enemies |
|---|---|---|---|---|
| < 100 m | — (0) | 0.175 | 0.476 (147) | 0.387 |
| 100–200 m | 0.004 (480) | 0.045 | 0.255 (51) | 0.070 |
| > 200 m | 0.000 (181) | 0.013 | 0.179 (28) | 0.024 |

574 s11 never lays on the player within 100 m and, laid at 100–200 m, fires at it 10× less than at an enemy at the same range; 571 s32 fires at the player more than at enemies. The player is not ignored for being far only: 574 discriminates it. Cause not measured (candidates: something the vision shows of the player — colour, model, immobility — or where the 574 tanks drive).
