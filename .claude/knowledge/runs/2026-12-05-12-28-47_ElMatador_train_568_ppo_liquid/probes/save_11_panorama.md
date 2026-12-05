# Run 568, save_11 — does the panorama learn? Does the turret sweep? (side 500)

| field | value |
|---|---|
| saves | save_0 (untrained) and save_11 (297 k, frontier bin 2) |
| binary | `build/arenai_agent/arenai_agent_probe` at `e79a8768`, no inference diff vs `801b4d17` |
| setup | side 500, 8 episodes, 32 tanks, stochastic, economy 10 / 2 / 30, CUDA, GPU shared with training 568; `--features --panorama_features` on s0 / s11, `--swap_panorama` on a second s11 pass; 2026-12-05 23:00–23:05 |
| question | the developer (« peut-être qu'il est juste en retard ») — does the panorama learn, does the gun sweep? |
| rules (written before) | decoding: side of the off-field nearest enemy, AUC ≥ 0.65 at s11 vs ≈ 0.50 at s0 ⟹ learned; 0.47–0.52 ⟹ not (562 s15). Swap: turret<5° drops beyond the episode spread ⟹ read |

## Decoding (`panorama_bearing_decoding.py`; linear, CV by tank-episode, ≤ 6 000 rows per class, AUC)

Side = left vs right, nearest living enemy at |yaw| 30–150° (gun frame); rear = |yaw| > 120° vs < 60°.

| task, band | n s0 / s11 | panorama enc. s0 | **panorama enc. s11** | head inputs s11 | main-view enc. s11 | shuffled s11 |
|---|---|---|---|---|---|---|
| side, < 60 m | 14 269 / 2 914 | 0.559 | **0.741** | 0.742 | 0.584 | 0.473 |
| side, 60–100 m | 23 706 / 13 029 | 0.558 | 0.534 | 0.469 | 0.471 | 0.511 |
| side, 100–200 m | 1 844 / 7 822 | 0.477 | 0.518 | 0.459 | 0.584 | 0.512 |
| rear, < 60 m | 12 884 / 5 579 | 0.485 | 0.749 | 0.776 | 0.728 | 0.473 |
| rear, 60–100 m | 21 621 / 15 354 | 0.544 | 0.619 | 0.672 | 0.619 | 0.511 |

(562 s15, side 1000: side < 60 m 0.499, s0 0.521.)

- **The panorama encodes the side of close enemies at s11**: 0.741 < 60 m vs 0.559 at s0, shuffled 0.47, main-view
  control 0.584 ⟹ the information comes from the panorama; it reaches the heads (head inputs 0.742). Rule met for
  < 60 m — **first time in the lineage** (562 s15 0.499). Not learned beyond 60 m (0.534 / 0.518).
- Rear task is contaminated by enemies in the main field (main-view 0.73): not counted.
- Caveat: n side < 60 m at s11 is 5× smaller than at s0 (the turret already faces close enemies more), 8 episodes,
  one seed. No 567 decoding at a matched save: comparison is to 562 only.

## Swap at s11 (8 episodes)

| metric | as is | panoramas swapped |
|---|---|---|
| turret<5° | **0.69 ± 0.06** | 0.60 ± 0.07 |
| nearest < 60 m: gun < 5° / > 90° | **0.49** / 0.24 | 0.40 / 0.34 |
| nearest 100–200 m: gun < 5° | **0.17** | 0.09 |
| hits per tank-second | **0.53 ± 0.16** | 0.40 ± 0.08 |
| hit/shell | **0.33 ± 0.02** | 0.29 ± 0.02 |
| one sign μ canon_x / median \|μ\| | 0.58 / 0.17 | 0.60 / 0.18 |

- Δ turret<5° −0.09 (≈ 2.8 se, beyond one episode sd), up from −0.05 at s7 (16 episodes) and the −0.05 / −0.06 of 567;
  hit/shell −0.04 (≈ 4 se). Rule met at the margin: **the turret starts reading the panorama**, consistent with the
  decoding. Effect still small; the plan's decision point (save ≈ 25) stands.

## Sweep

| checkpoint | one-sign share of turret command (probe, side 500) | median \|μ canon_x\| |
|---|---|---|
| 568 s3 / s5 / s7 / s11 | 0.58 / 0.58 / 0.58 / 0.61 | 0.15 / 0.14 / 0.15 / 0.16 |
| 567 s3 / s32 | 0.61 / 0.62 | 0.19 / 0.23 |
| 562 s15 (labelled « balaie sans cesse ») | 0.89–0.91 | — |

Game match s11: one-direction 0.58 / 0.59 (567 s32 0.63 / 0.66), turret |command| 0.11–0.13 vs 0.17.
⟹ **No sweep** at any save; 568 turns less and slower than 567 s32 (labelled « balaie très lentement voire quasi pas »).
