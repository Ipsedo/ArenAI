# Probe train_570 save_2 vs train_568 save_2 — side 500

- Both saves at index ≈ 54 k, bin 0 (side 250–334): side 500 is out of training distribution.
- Binary `build/…/arenai_agent_probe` at `66b53bac` (15:09); no inference diff vs 570 (`37d5f521`) nor 568 (`801b4d17`).
- 4 episodes, 32 tanks, stochastic, run economy (10 / 2 / 30). GPU shared with training 570 (running).
- Question: does 570 (aim shaping c = 1) sweep the turret where 568 (c = 100) did not?

| metric | 568 s2 (c 100) | 570 s2 (c 1) |
|---|---|---|
| turret one-sign share, pooled (μ canon_x, step ≥ 10) | 0.554 | 0.580 |
| one-sign per tank-episode p50 / p90 | 0.540 / 0.652 | 0.556 / 0.697 |
| turret < 5° | **0.611** | 0.414 |
| median turret angle to target | **3.6°** | 6.3° |
| σ canon_x / canon_y median | 0.119 / 0.144 | 0.273 / 0.291 |
| \|μ canon_x\| median | 0.190 | 0.141 |
| hit/shell | **0.209** | 0.129 |
| shots < 5° share | **0.609** | 0.431 |
| reserve emptied (tank-episodes) / 1st empty p50 | 0.977 / 3.1 s | 1.000 / 2.9 s |
| p_fire aligned < 5° / off-axis ≥ 20° | 0.565 / 0.550 | 0.603 / 0.530 |

Sweep metric: per tank-episode share of decisions whose sign(μ canon_x) equals the majority sign, pooled (definition of 567 s7 note).
Random reference 562 s0 0.56; 567 s7 0.62–0.65; 562 s15 0.90.

## Reading
- No sweep in either at s2: 0.58 vs 0.55, both at the random floor (0.56). The answer to « does it sweep again » is no at 54 k; 567 only showed a weak bias at s7 (0.62–0.65) and grew with side/D, so s2 cannot exclude a later sweep.
- What c = 100 bought at s2 and c = 1 lost: turret on target (< 5° 0.61 vs 0.41), turret σ halved (0.12 vs 0.27), hit/shell 0.21 vs 0.13. 570's turret looks like an untrained-σ turret (initial σ 0.3).
- Trigger: neither selective (aligned vs off-axis within 0.07); both dump the reserve in ≈ 3 s.

## Next
- Re-measure one-sign at 570 s7 (567 s7 had 0.62–0.65) and at a side ≥ 700 once bin 1 opens.
