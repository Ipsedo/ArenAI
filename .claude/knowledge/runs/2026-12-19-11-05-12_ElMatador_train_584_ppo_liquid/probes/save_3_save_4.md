# 584 save_3 (81k), save_4 (108k) — probe, side 290, 4 episodes, stochastic

2026-12-19 16:09, binary `856926bf` (no inference diff with run code `4254bcf3`), GPU shared with
run 584 training. Economy from `config.json`: 10 shells, +2 per hit, max 30. Readings:
`reserve_reading.py` (mean ± sd over episodes; se of difference vs s1).

| side 290 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| armed p_fire aligned (< 5°, < 40 m) | 0.71 | — | 0.84 | 0.90 |
| armed p_fire off axis (≥ 20°) | 0.62 | — | 0.59 | 0.63 |
| trigger ratio | 1.15 | 1.29 | 1.40 | 1.39 |
| deterministic fires off axis | — | — | — | 0.60 |
| shots fired ≥ 20° off axis | 0.14 | — | 0.14 | 0.18 |
| shells per tank by 3 s | 10.3 | — | 10.3 | 11.1 |
| shots/s per tank | 1.49 | 1.97 | 2.29 | 2.75 |
| hit/shell | 0.22 | 0.27 | 0.27 | 0.30 |
| tank-episodes emptied | 0.91 | 0.85 | 0.82 | 0.71 |
| first empty p50 (s) | 2.8 | 3.0 | 3.8 | 4.5 |
| median life (s) | 12.8 | — | 9.8 | 8.8 |

## Reading

- Trigger: aligned p_fire rises 0.71 → 0.90 (+24 se vs s1), off-axis stays at 0.6. The trigger
  learns to fire more when aligned; it does not learn to hold off axis. Aligned-close count at
  s4 is 247, under the 300 floor for the ratio; the aligned p_fire rise itself is consistent
  across episodes (sd 0.009).
- Dump: not receding by restraint. Shells fired by 3 s go up (10.3 → 11.1, +2.1 se), shots/s
  ×1.8. Emptied falls 0.91 → 0.71 and first empty moves 2.8 → 4.5 s, explained by refill
  (hit/shell 0.22 → 0.30 at +2 shells per hit) and shorter lives (12.8 → 8.8 s; a tank killed
  before emptying counts as not emptied), not by holding fire. Not isolated: refill and death
  are not separated from restraint by this probe.
- Deterministic mode would still fire off axis (0.60 > 0.5).
