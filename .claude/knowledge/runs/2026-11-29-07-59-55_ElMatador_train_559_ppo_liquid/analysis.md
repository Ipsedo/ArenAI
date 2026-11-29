# train_559_ppo_liquid — CSV analysis (2026-11-29 13:43, running)

ppo_liquid, launched 2026-11-29 07:59:55, last row 13:43, index 376 k (save_13, `save_every` 27 k), D 850, 65.6 k steps/h (2.10 M tank-steps/h). Effective commit `e18fb09c` (clean tree, binary `cmake-build-release` 07:59), certain.

## What this run tests
Single change vs 558 (`5f3a41fe`), config identical: actor liquid cell split into a drive cell (dir_x, dir_y heads) and an aim cell (canon, fire, zoom heads), 128 neurons each, shared encoders (decisions.md 2026-11-29). Hypothesis: 558's throttle collapse and trigger collapse (s14→s21) come from drive/aim interference inside the shared cell.

## CSV reading (equal index = equal D, curriculum index-driven, milestones identical to 558)
| index window | D | hit 558/559 | kill | fire | miss (m) | Hd | α_dir_y 558/559 |
|---|---|---|---|---|---|---|---|
| ≤100 k | 293 | 0.122/0.116 | 16.2/15.2 | 1.23/1.18 | 25/25 | 0.68/0.68 | 6.1e-4/6.2e-4 |
| 100-200 k | 431 | 0.150/0.138 | 22.5/20.3 | 1.32/1.09 | 33/32 | 0.65/0.66 | 2.7e-4/3.5e-4 |
| 200-280 k | 584 | 0.144/0.133 | 20.9/21.0 | 1.24/1.32 | 36/41 | 0.55/0.60 | 1.4e-4/6.1e-4 |
| 280-330 k | 728 | 0.174/0.145 | 22.7/22.3 | 1.20/1.30 | 38/47 | 0.44/0.51 | 1.2e-4/1.15e-3 |
| 330-377 k | 812 | 0.202/0.189 | 22.9/23.9 | 1.05/0.99 | 36/47 | 0.39/0.46 | 1.8e-4/1.57e-3 |

## Diagnosis
- Established (code-imposed direction, ×9 beyond noise): α_dir_y rises from 200 k (1.6e-3 at 376 k vs 558 1.8e-4) ⟹ the throttle entropy sits below its target **earlier** than in 558 (558's α ×18 came later). The split does not remove the throttle-σ pressure; it appears sooner.
- Established: miss +9-11 m from D 600 (47 vs 36-38 m at D 700-800).
- Within noise: hit −0.01..−0.03, kill, fire, ev.
- Hd decays slower (0.46 vs 0.39): zoom/fire entropy kept longer.
- Undecided: the trigger collapse of 558 lies at s14→s21 (380-570 k), not reached; D 900 stall (558: 404 k) not reached.

## Options (no decision)
- Probe save_13 (drive σ export `d0739462`): is dir_y σ already collapsed? prediction if split protects drive: σ ≥ 0.09; if not: ≈ 0.025 like 558.
- Game match 559 s13/s14 vs 558 s14 at the same index (M7).
- Markers: fire at 430-600 k (558: 1.4 → 0.2-0.6), D 950 by ~460 k, α_dir_y trend; probe s21 p_fire aligned (558: 0.19).
