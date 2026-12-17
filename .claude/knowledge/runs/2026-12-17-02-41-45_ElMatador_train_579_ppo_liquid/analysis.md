# train_579_ppo_liquid — analysis at 147 k (running)

- Agent ppo_liquid, launched 2026-12-17 02:41, last row 08:38, index 147 k, 24.8 k steps/h, 32 tanks.
- Effective commit `ce348400` (high confidence: launched 3 min after it, config identical to 578).

## What this run tests

578 + `ce348400` (liquid state restarted at episode starts inside the training chunk re-run),
single variable. Hypothesis: the act-time / re-run mismatch (78 % of first decisions after a
mid-chunk start beyond the clip, 578 s2) slowed learning and explains 578's lag behind 570.

## CSV reading (15 k windows, spawn bin 0 until 110 k)

| index window (k) | 30–45 | 45–60 | 60–75 | 75–90 | 90–105 |
|---|---|---|---|---|---|
| hit 570 | 0.232 | 0.249 | 0.276 | 0.310 | 0.322 |
| hit 578 | 0.187 | 0.213 | 0.218 | — | — |
| hit 579 | 0.165 | 0.209 | 0.230 | 0.255 | 0.257 |
| kill/ep 570 | 6.90 | 7.69 | 9.54 | 11.90 | 13.13 |
| kill/ep 578 | 4.19 | 5.54 | 5.68 | — | — |
| kill/ep 579 | 3.12 | 4.90 | 6.56 | 8.08 | 8.63 |

Bin 1 opens at 110 k. Then hit 0.257 → 0.185 and kill/ep 8.6 → 3.7 (135–147 k), on bin-0
episodes too (side ≤ 334: hit 0.200, kill 4.65, n = 15 rows) ⟹ not only the harder spawns.
Co-moving: Hc −0.21 → +0.13 from 105 k while every α sits at its floor 1e-4; kl 0.018 → 0.009,
clip 0.18 → 0.11, fire 0.88 → 0.65. ev flat (0.80–0.83).

## Diagnosis

- Within noise: 579 vs 578 at equal index up to 71 k (hit 0.209 vs 0.213 at 45–60 k; 0.230 vs
  0.218 at 60–75 k). The fix shows no acceleration in the CSV.
- Established: 579 still behind 570 (≈ 20–30 k late in hit, kill/ep 8.6 vs 13.1 at 90–105 k).
- Undecided: the regression after 105 k, concurrent with the bin-1 opening and the Hc rise
  (continuous entropy rising while α decreases is unexplained).

## Options and markers

- Probe save_5 vs a save before 105 k (act-time vs re-run probe: does the mismatch vanish?).
- Watch hit / kill on bin-0 rows after 150 k: recovery or continued decline; Hc trajectory.
