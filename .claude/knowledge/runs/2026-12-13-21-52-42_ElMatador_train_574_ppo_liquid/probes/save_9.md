# Run 574, save_9 — reserve, panorama swap, far aim (side 500)

| | |
|---|---|
| save | save_9, index ≈ 243 k, frontier bin 1 (bin 2 closed: side 500 is beyond the trained sides) |
| binary | `build/arenai_agent/arenai_agent_probe` at `bae7df27` (run `c0b7920c`); `--force`: the diff is the reward only (shell passing distance, aim potential), no network / observation / dynamics change |
| setup | side 500, 8 episodes, 32 tanks, sampled actions, economy 10 / 2 / 30, CUDA, GPU shared with training 574; plain pass 06:56–06:58, `--swap_panorama` pass 06:58–07:00 (2026-12-14) |
| references | 571 save_19 / save_32 side 500 true-geometry exports (true pose for angles; 574's angles carry the one-frame lag, ≈ 1° noise on a moving gun — biases 574's < 5° readings down, not up) |
| readers | `reserve_reading.py`, `far_aim_reading.py` (new, per best-target distance bucket), `probe_metrics.analyze` |

## Reserve (mean ± sd over 8 episodes; (x) = (574 − ref) / se)

| | 574 s9 | 571 s19 | 571 s32 |
|---|---|---|---|
| shells per tank by 5 s | 10.8 ± 0.3 | 11.9 (−3.5) | 10.6 (+0.7) |
| first empty reserve, median s ↑ | 6.4 | 5.7 (+1.0) | **9.2** (−2.8) |
| emptied by 10 s ↓ | 0.555 | 0.555 (0.0) | **0.348** (+4.1) |
| dry among alive at 10 s ↓ | 0.685 | 0.608 (+1.2) | **0.411** (+4.4) |
| hit / shell ↑ | 0.296 | 0.317 (−1.4) | **0.338** (−2.5) |
| shots ≥ 20° off axis ↓ | 0.198 | 0.147 (+3.5) | **0.129** (+6.2) |
| armed p_fire < 5° & < 40 m | 0.615 | 0.973 (−32) | 0.963 (−24) |
| armed p_fire ≥ 20° off ↓ | 0.214 | 0.128 (+4.3) | **0.123** (+4.9) |

Opening salvo unchanged (≈ 15 shells per tank by 10 s, as 571 at every save); reserve not held. The trigger is **less selective** than 571's: near aligned p_fire 0.61 vs 0.97, off-axis 0.21 vs 0.13.

## Panorama swap (turret < 5° of a target, step ≥ 10, per-episode mean ± sd)

As is 0.490 ± 0.066, swapped 0.497 ± 0.061 (Δ +0.007, 0.2 se). 570 s36 lost 0.151 (3.5 se), 570 s4 0.084. ⟹ at s9 the turret does not read the panorama. Far buckets also unchanged (100–150 m 0.449 → 0.453).

## Far aim (armed decisions with turret < 5° of the best target; shots by best-target distance)

| distance | 574 s9 aligned | 571 s19 | 571 s32 | 574 hit/shell | 571 s19 | 571 s32 | median angle at fire 574 / s19 / s32 |
|---|---|---|---|---|---|---|---|
| 0–60 m | **0.70** | 0.68 | 0.69 | **0.73** | 0.74 | 0.60 | 1.5° / 2.5° / 2.3° |
| 60–100 m | 0.57 | 0.58 | **0.62** | **0.55** | 0.52 | 0.51 | 1.2° / 2.3° / 1.7° |
| 100–150 m | **0.45** | 0.31 | 0.40 | 0.28 | 0.21 | **0.29** | 1.8° / 3.6° / 2.5° |
| 150–250 m | 0.28 | 0.25 | **0.30** | 0.08 | 0.10 | **0.12** | 6.6° / 6.3° / 4.3° |
| > 250 m | 0.38 | **0.40** | 0.37 | 0.06 ± 0.04 | **0.13** ± 0.06 | 0.13 ± 0.06 | 4.6° / 3.9° / 3.7° |

Within 150 m the gun fires closer to the solution than 571 (median angle at fire 1.2–1.8° vs 1.7–3.6°) and is laid at 100–150 m more often than s19 (0.45 vs 0.31, ≈ 1.4 sd), at a hit rate equal to s32. Beyond 150 m no gain; beyond 250 m hit / shell 0.06 vs 0.13 (≈ 1.5 sd). One seed; s9 trained 3.5× fewer steps than s32 and never at side 500.

## Conclusions

- Established: opening salvo and early emptying ≡ 571 s19, worse than 571 s32; trigger less selective than 571 (p_fire near aligned 0.61 vs 0.97, −24 se).
- Established: panorama not read by the turret at s9 (swap Δ 0.007).
- Lead (one seed, unequal training): tighter fire angle under 150 m; no far gain beyond 150 m.
