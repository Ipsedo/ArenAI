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

## Acquisition, panorama use, shot range (existing exports, scratch `find_range.py`, < 1 min)

Nearest < 150 m; « toward » = per-decision drop of |yaw| on consecutive decisions of the same nearest (distance jump < 5 m), mean ± se over episodes; includes enemy and chassis motion, comparable across runs only. Sign: corr(μ, sign yaw) < 0 = toward (μ canon_x −0.45 at 5–22.5°).

| |yaw| band | 573 s16 toward (°/dec) | 571 s19 | 571 s48 | 573 corr(μ_o, side) | 573 corr(μ_x, side) |
|---|---|---|---|---|---|
| 0–5° | −2.16 ± 0.09 | −1.02 | −0.73 | −0.20 | |
| 5–22.5° | 0.32 ± 0.10 | −0.05 | 0.60 | −0.38 | −0.45 |
| 22.5–39.6° | 0.90 ± 0.11 | 0.33 | 0.35 | −0.20 | −0.13 |
| 39.6–60° | 0.12 ± 0.09 | 0.31 | 0.19 | +0.01 | −0.02 (39.6–90) |
| 60–90° | 0.47 ± 0.07 | 0.25 | 0.18 | −0.07 | |
| 90–180° | 0.91 ± 0.04 | 0.71 | 0.41 | −0.02 | −0.03 |

- Panorama not read for the direction: beyond 39.6° (seen by the panorama only, zoom on 100 %) neither $\mu_o$ nor $\mu_x$ depends on the enemy's side (|corr| ≤ 0.07, sampled jump toward 0.48–0.51 = chance); inside the main view both point toward it. $|\mu_o|$ 0.25–0.29 and $|a_o|$ 0.31–0.33 in every band: side-blind jumps.
- Off-field entries: an enemy beyond 40° reaches the field (< 22.5°) in 0.90 of cases, median 2.2 s (571 s19 0.82 / 3.3 s, s48 0.68 / 3.6 s) — consistent with a side-blind random walk of the jump, not with an informed turn.
- On target the gun leaves faster: 0–5° band −2.16 vs −1.02 / −0.73 °/dec; turret < 5° of the nearest 0.19 vs 0.215 / 0.242 — matches the weaker game « armed within 5° » (0.15 vs 0.20–0.33).
- Shot range (shots from step 10, distance of the aimed target): median 120 m (571 s19 109, s48 123), > 100 m 0.57 (0.57 / 0.60), > 150 m 0.43 (0.38 / 0.41) with hit / shell 0.17 (0.13 / 0.15); 0–60 m 0.64, 60–100 m 0.51, 100–150 m 0.22. Game: impacts on the player median 52 m (571 s48 74 m, 570 s19 40 m), > 100 m 0.10.
