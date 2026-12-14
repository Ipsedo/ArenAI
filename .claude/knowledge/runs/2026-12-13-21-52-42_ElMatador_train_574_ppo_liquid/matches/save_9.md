# Run 574, save_9 — game match vs 571 save_32

Binary `build/arenai_agent/arenai_agent_match` at `bae7df27` (reward-only diff vs `c0b7920c`). Sides 500 / 1000, 8 matches each, seeds 0–7, GPU shared with training 574, 2026-12-14 07:00–07:15. Reference 571 save_32 (E4 reference of the plan; not the lineage's best — 570 s36). save_9 ≈ 243 k vs save_32 ≈ 864 k: unequal training, not the E4 decision (save_32).

| criterion | 574 s9 side 500 | 571 s32 side 500 | 574 s9 side 1000 | 571 s32 side 1000 |
|---|---|---|---|---|
| armed within 5° of a target ↑ | 0.15 ± 0.08 | **0.25** ± 0.22 | 0.09 ± 0.04 | **0.18** ± 0.08 |
| alive dry at 10 s ↓ | 0.47 ± 0.12 | **0.37** ± 0.10 | **0.36** ± 0.10 | 0.37 ± 0.12 |
| alive dry at 30 s ↓ | 0.79 ± 0.06 | **0.60** ± 0.13 | 0.60 ± 0.18 | **0.51** ± 0.21 |
| alive dry at 60 s ↓ | 0.82 ± 0.09 | **0.65** ± 0.23 | 0.77 ± 0.07 | **0.62** ± 0.20 |
| armed at end / tanks ↑ | 0.05 ± 0.06 | **0.16** ± 0.10 | 0.03 ± 0.05 | **0.23** ± 0.13 |
| matches ending all dry ↓ | 0.50 | **0.12** | 0.62 | **0.00** |
| kills / tank ↑ | 0.25 ± 0.08 | **0.48** ± 0.14 | 0.09 ± 0.07 | **0.14** ± 0.10 |
| hit / shell ↑ | 0.24 ± 0.05 | **0.33** ± 0.06 | 0.09 ± 0.06 | **0.15** ± 0.08 |
| player killed ↑ | 0.12 | **1.00** | 0.12 | **0.62** |
| armed gun < −5° ↓ | 0.50 ± 0.21 | **0.30** ± 0.21 | 0.46 ± 0.20 | **0.40** ± 0.21 |

Worse first: side 500 dry at 30 s 0.79 vs 0.60 and kills / tank 0.25 vs 0.48 beyond both sds; half the matches end with every enemy dry (571: 1 / 8 and 0 / 8); « canon bas » higher at side 500 (0.50 vs 0.30, within sds). Side 1000: every criterion lower or equal, within sds except armed at end (0.03 vs 0.23).

Prediction: worse than 571 save_32 in game (« vide ses obus, ne tue pas »). Not a verdict on the run (save_9, one save of three needed). No game label for these saves.
