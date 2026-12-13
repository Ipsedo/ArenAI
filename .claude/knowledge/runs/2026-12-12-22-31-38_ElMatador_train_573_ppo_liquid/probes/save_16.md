# train_573 save_16 — probe, side 500, 16 episodes, sampled (2026-12-13 11:57–12:06)

- Index 432 k, frontier bin 1 (bin 2 opens 436 k). Binary `build/` of 2026-12-12 22:17 (HEAD `577a92d8`): `heading_lead.cpp` edited 22:16:23 with the cubic jump, object built 22:16:31 ⟹ equals the run's inference code (`60b3885b`); script check: no inference diff. GPU shared with the 573 training.
- Off-field share (protocol quantity; nearest < 150 m, all decisions, $|\text{yaw}|$ bands; definition reproduces M41 on 571 s48: 0.349 / 0.060 / 0.591):

| save | < 22.5° | 22.5–39.6° | > 39.6° ↓ |
|---|---|---|---|
| 573 s16 | 0.361 ± 0.018 | 0.084 ± 0.004 | **0.555 ± 0.017** |
| 571 s19 (side 500 truegeom, 8 ep) | 0.307 ± 0.021 | 0.065 ± 0.002 | 0.629 ± 0.021 |
| 571 s10 (side 300) | 0.332 | 0.068 | 0.600 |
| 571 s48 (side 500, 32 ep) | 0.349 | 0.060 | 0.591 |

  −4 to −7 points vs 571 (−2.7 se vs s19), short of the protocol's −10; zoom on 100 % of decisions as in 571.
- Reserve (`reserve_reading.py` vs 571 s19 side 500): emptied by 10 s 0.32 vs 0.56 (−4.9 se), dry among living at 30 s 0.73 vs 0.94 (−5.6 se), first empty median 11.4 vs 5.4 s, hit / shell 0.330 vs 0.317 (+1.1 se), off-axis armed trigger 0.067 vs 0.128 (−3.9 se), shots ≥ 20° off 0.116 vs 0.147 (−2.6 se). One seed, different saves (432 k vs 535 k).
- Heads: σ canon_o median 0.24 (p10 0.04, p90 0.46), |μ| canon_o 0.20, no saturation; σ canon_x 0.32, canon_y 0.23.
- Trigger: aligned & close 0.76 (n 200, noise), off-axis 0.064, ratio 11.9; turret < 5° 0.387.
