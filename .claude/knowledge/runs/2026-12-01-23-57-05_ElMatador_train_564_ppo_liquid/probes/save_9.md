# 564 save_9 — probe at side 350, in distribution (2026-12-02)

Run 564, save_9 ≈ 243 k, **D 350**. Binary `build/arenai_agent/arenai_agent_probe` built 08:49,
no inference diff with the run code `fe4dd322`. Train rules, game shell rule, 32 tanks,
4 episodes, side 350, stochastic. Launch authorised by the developer (G7), 09:06:02 → 09:06:59,
GPU shared with the running training.

Purpose: second point of the aligned-shot ceiling by distance (after s8 side 300), against the
0.34 hit/shell bar the curriculum implies ($\rho > 0.5$, see `run.md`). Decision rule written
before the launch: + 0.1 at 110–150 m vs s8 ⟹ the ceiling still grows; else the stall
prediction stands.

| measure (side 350) | 564 s9 | 564 s8 side 300 |
|---|---|---|
| hit / shell | 0.359 | 0.356 |
| p_al / p_off (ratio) | 0.778 / 0.268 (2.9, n 215) | — / 0.356 |
| shots at 0–5°: share, hit/shell | 0.661, 0.478 | 0.626, — |
| shots ≥ 20°: share, hit/shell | 0.097, 0.016 | — |
| % emptied, empty_s median | 0.695, 5.6 s | 0.69, — |
| disarmed share | 0.389 | 0.36 |
| turret < 5° | 0.536 | — |
| σ canon x / y median | 0.239 / 0.248 | — |
| kills per episode (log) | 13–16 | 15–18 |

Hit/shell of the shots fired off the best-aligned target by less than 2° (5°), by its distance:

| distance (m) | s8 < 2° (shells) | s9 < 2° (shells) | s8 < 5° | s9 < 5° |
|---|---|---|---|---|
| 30–45 | 0.81 (119) | 0.93 (101) | 0.75 | 0.84 |
| 45–60 | 0.64 (198) | 0.70 (210) | 0.55 | 0.66 |
| 60–80 | 0.55 (110) | 0.53 (164) | 0.44 | 0.45 |
| 80–110 | 0.48 (96) | 0.37 (93) | 0.34 | 0.28 |
| 110–150 | 0.31 (61) | 0.51 (100) | 0.30 | 0.34 |
| 150–250 | 0.35 (126) | 0.32 (92) | 0.30 | 0.23 |
| pooled 80–250 | 0.385 (283) | 0.400 (285) | 0.313 (776) | 0.284 (834) |

## Verdict

Undecided on the written rule, within noise: 110–150 m rises by 0.20 (rule literally met) while
80–110 m falls by 0.11 with the same counts (60–100 shells per band, sd of a difference
≈ 0.07). Pooled beyond 80 m the ceiling does not move: 0.385 → 0.400 under 2°, 0.313 → 0.284
under 5°. Under 60 m it rises (0.81 → 0.93, 0.64 → 0.70). So at s8–s9 gunnery, shots within 2°
clear the 0.34 bar beyond 80 m by ≈ 0.05 only and shots within 5° do not: the stall prediction
stands as a prediction, D having meanwhile reached 400 at 257 k.

## Next

- Same table at a save where D ≥ 550 ($d_{min}$ ≥ 58 m), where 80–150 m is in distribution.
