# Run 574, save_11 — reserve, panorama swap, far aim (side 500)

Setup as `save_9.md` (binary `bae7df27`, `--force`, reward-only diff; side 500, 8 episodes, sampled, 10 / 2 / 30, GPU shared with training 574), 2026-12-14 07:18–07:23. save_11 ≈ 297 k, frontier bin 1. Last save at launch, resolved by `--save last`.

## Reserve (mean ± sd over 8 episodes; (x) = (s11 − ref) / se)

| | 574 s11 | 574 s9 | 571 s32 |
|---|---|---|---|
| shells per tank by 10 s ↓ | **13.6** | 15.2 (−5.5) | 15.1 (−3.9) |
| first empty reserve, median s ↑ | 8.2 | 6.4 (+2.8) | **9.2** (−1.0) |
| emptied by 10 s ↓ | 0.461 | 0.555 (−2.1) | **0.348** (+2.3) |
| dry among alive at 10 s ↓ | 0.561 | 0.685 (−2.3) | **0.411** (+2.6) |
| hit / shell ↑ | 0.299 | 0.296 | **0.338** (−2.5) |
| shots ≥ 20° off axis ↓ | 0.187 | 0.198 | **0.129** (+8.0) |
| armed p_fire < 5° & < 40 m | 0.476 ± 0.146 | 0.615 | 0.963 |

Sampled play: salvo smaller than s9 (−1.6 shells per tank by 10 s), still above 571 s32 in emptying; trigger still less selective than 571.

## Panorama swap

Turret < 5° 0.437 ± 0.054 → 0.441 ± 0.046 (Δ +0.004): not read, as at s9.

## Far aim (hit / shell by best-target distance)

| | < 60 | 60–100 | 100–150 | 150–250 | > 250 m |
|---|---|---|---|---|---|
| 574 s11 | **0.74** | **0.60** | **0.32** | 0.08 ± 0.03 | 0.09 ± 0.06 |
| 571 s32 | 0.60 | 0.51 | 0.29 | **0.12** ± 0.06 | **0.13** ± 0.06 |

Median angle at fire 1.3 / 1.3 / 2.0° under 150 m vs 2.3 / 1.7 / 2.5°. Beyond 150 m no gain (within sds, below 571).
