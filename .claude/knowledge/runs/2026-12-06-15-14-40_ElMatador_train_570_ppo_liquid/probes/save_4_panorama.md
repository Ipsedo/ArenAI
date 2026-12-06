# Run 570, save_4 — sweep, panorama decoding and swap (side 500)

| field | value |
|---|---|
| saves | save_0 (untrained), save_4 (≈ 108 k, bin 0 only) |
| binary | `build/arenai_agent/arenai_agent_probe` at `66b53bac`, no inference diff vs `37d5f521` |
| setup | side 500, 8 episodes, 32 tanks, stochastic, economy 10 / 2 / 30, CUDA, GPU shared with training 570; `--features --panorama_features` on s0 / s4, `--swap_panorama` on a second s4 pass; 2026-12-06 19:51–19:56 |
| question | the developer: does it sweep again? does the panorama start learning? |
| rules (written before) | sweep: one-sign ≥ 0.65 (random 0.56). Decoding: side of nearest off-field enemy < 60 m, AUC ≥ 0.65 vs ≈ 0.56 at s0 ⟹ learned. Swap: turret<5° drops beyond episode spread ⟹ read |

## Sweep and swap (step ≥ 10; ± = sd over 8 episodes)

| metric | s4 as is | s4 swap |
|---|---|---|
| one sign μ canon_x | 0.558 | 0.582 |
| median \|μ canon_x\| | 0.205 | 0.200 |
| median σ canon_x | 0.251 | 0.267 |
| turret<5° (best_angle) | **0.512 ± 0.054** | 0.428 ± 0.048 |
| hit/shell | **0.191** | 0.156 |
| hits per tank-second | **0.146 ± 0.060** | 0.099 ± 0.054 |

s0 one-sign 0.906 is meaningless (|μ| 0.005: sign of a near-zero bias).

## Decoding (`panorama_bearing_decoding.py`, linear, CV by tank-episode, AUC)

| task, band | n s0 / s4 | panorama enc. s0 | **panorama enc. s4** | head inputs s4 | main-view enc. s4 | shuffled s4 |
|---|---|---|---|---|---|---|
| side, < 60 m | 15 549 / 7 986 | 0.616 | **0.844** | 0.808 | 0.491 | 0.505 |
| side, 60–100 m | 22 194 / 14 605 | 0.551 | **0.689** | 0.640 | 0.540 | 0.504 |
| side, 100–200 m | 2 493 / 2 797 | 0.473 | 0.530 | 0.279 | 0.347 | 0.487 |
| rear, < 60 m | 14 928 / 17 358 | 0.478 | 0.849 | 0.800 | 0.669 | 0.505 |

568 s11 (297 k, c 100): side < 60 m 0.741, 60–100 m 0.534; 562 s15 0.499.

## Reading
- **No sweep at s4**: one-sign 0.558 = random floor (568 s4 0.59).
- **Panorama learned and read at 108 k**: side < 60 m AUC 0.844 (s0 0.616, main-view control 0.491) and 60–100 m 0.689 (s0 0.551) — earlier and farther than 568 (0.741 / 0.534 at s11, 297 k); reaches the heads (0.808 / 0.640). Swap Δ turret<5° −0.084 (≈ 3.3 se of the 8-episode means), hit/shell −0.035, hits/tank-s −32 % ⟹ the turret reads it (568: −0.09 at s4 with 4 episodes ≈ 1.4 sd, −0.09 at s11 2.8 se).
- Not learned beyond 100 m (0.530). Aim below 568 s4 (turret<5° 0.51 vs 0.61, hit/shell 0.19 vs 0.22, σ canon_x 0.25 vs 0.10).
- One seed; s0 side < 60 m is already 0.616 (higher than 568's s0 0.559).
