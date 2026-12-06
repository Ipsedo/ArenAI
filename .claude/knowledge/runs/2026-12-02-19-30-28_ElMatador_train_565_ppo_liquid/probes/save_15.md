# train_565_ppo_liquid — probe save_15 (sides 400 / 707 / 1000 / 1414)

| | |
|---|---|
| save / index / D | save_15, ≈ 405 k, D 400 (D 450 from 408 k) |
| binary | `build/arenai_agent/arenai_agent_probe`, built 2026-12-02 08:49 (game shell rule + spaced spawn); no inference diff vs run code |
| mode | 4 episodes per side, stochastic, 32 tanks, shells 10 / +2 per hit / max 30, GPU free (run stopped) |
| purpose | profile of competence vs side for the learning-progress curriculum plan (`.claude/plans/2026-12-03_learning-progress-curriculum.md`, E0); launch authorised 2026-12-03 (G7); took 5 min 14 s (announced ~4) |

## Summary

| side | $d_{min}$ (m) | kills / tank | hit/shell | h < 5° | shots < 5° | turret < 5° | p_al / p_off | %emptied | %disarmed | median target dist (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| 400 (in distribution) | 42 | **0.54** (16–19 / 32) | **0.374** | **0.456** | **0.66** | **0.37** | 0.64 / 0.05 | **0.66** | **0.41** | – |
| 707 (≡ game side 500, 16 tanks) | 75 | 0.12 (1–6) | 0.199 | 0.318 | 0.51 | 0.29 | 0.64 / 0.045 | 0.96 | 0.68 | 224 |
| 1000 | 106 | 0 (0 in 4 ep.) | 0.047 | 0.103 | 0.35 | 0.25 | – / 0.057 | 0.98 | 0.74 | 329 |
| 1414 (≡ match side 1000) | 150 | 0 (0 in 4 ep.) | 0.012 | 0.040 | 0.29 | 0.21 | 0.19 (n 5) / 0.039 | 0.98 | 0.77 | 487 |

Hits per episode (32 tanks): 284–316 / 62–141 / 13–20 / 1–7 at 400 / 707 / 1000 / 1414.

## Reading

- Competence collapses beyond the trained distribution: kills per tank 0.54 → 0.12 → 0 → 0; the
  kill-based signal $\rho$ is exactly 0 at sides ≥ 1000 on every episode, while hits stay
  non-zero (13–20 and 1–7 per episode).
- Trigger stays selective at every side (off-axis p_fire 0.04–0.06); what degrades is the
  alignment (turret < 5° 0.37 → 0.21) and the hit rate of aligned shots (0.46 → 0.04) with
  distance.
- Reserve: at 707–1414, 96–98 % of tank-episodes empty it (median first empty 12–14 s) vs 66 % at
  400 where refunds sustain it — same out-of-distribution dump as 564 s8 at 550 / 1000.
- Random floor (564 s0, sides 707 / 1414): hit/shell 0.23 % / 0.16 %; s15 at 1414 (1.2 %) is ×7 the
  floor, at 1000 (4.7 %) far above it.

## Consequences for the curriculum plan

- A teacher fed with $\rho$ (kills) sees no change at all in bins ≥ 1000 until the first kill:
  ALP = 0 there, only the uniform share $\varepsilon$ visits them. A hit-based signal changes
  there (hits per tank-episode 0.03–0.6).
