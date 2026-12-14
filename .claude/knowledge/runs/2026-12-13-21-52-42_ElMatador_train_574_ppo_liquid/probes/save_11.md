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

## Remedy probes (2026-12-14 10:11–10:30, G7 « Lancer »)

New probe options `--brake_below`, `--vernier`, `--idle_every` (probe-local); known answer on 1 episode each: brake ⟹ canon command 0 on 0.88 of decisions within 1.5° (0.10 elsewhere), vernier ⟹ corr(command, yaw) −0.80 within 1.5°, idle ⟹ idle tanks never fire (drift ≤ 11 m, pushed or on slope). Then 8 episodes each, side 500, sampled, GPU shared with training 574. Readers `gesture_visits.py`, `far_aim_reading.py`, `idle_target_reading.py`. Reference = `save_11_side500` (today).

| metric (mean ± sd; (se) vs today) | today | brake < 3° | oracle fine lay < 2° | zoom forced on | oracle pitch (policy yaw) |
|---|---|---|---|---|---|
| settled on target ↑ | 0.063 | 0.048 (−1.6) | 0.088 (+2.2) | 0.039 (−2.9) | 0.063 (0.0) |
| off-field turned within 3 s ↑ | 0.064 | 0.038 (−2.3) | 0.046 (−2.5) | 0.021 (**−6.8**) | 0.072 (+1.1) |
| hits per tank ↑ | 5.42 ± 0.71 | 4.51 (−2.3) | 5.20 (−0.4) | 4.66 (−1.7) | 4.47 (−1.9) |
| hit / shell 60–100 m ↑ | 0.60 | 0.50 | 0.60 | 0.51 | 0.48 |
| hit / shell 150–250 m ↑ | 0.082 ± 0.028 | 0.129 ± 0.050 | 0.069 | **0.162 ± 0.047** (≈ +4 se) | 0.056 |

Idle tanks (`--idle_every 4`): armed within 5° of an idle nearest under 100 m 0.118 vs active 0.077, p_fire there 0.56 vs 0.58 (n 3919 / 9321); 100–200 m idle n 341, never laid (active 0.017).

Verdicts: brake fails (fewer hits); a perfect fine lay under 2° raises the settled share but **not the hits** (+0 at 60–100 m, 5.20 vs 5.42 per tank) ⟹ the last 2° are not what limits hits at this save; forced zoom doubles far hits (150–250 m 0.082 → 0.162) but loses acquisition (turned −6.8 se, within 5° −4.8 se); oracle pitch with policy yaw is an invalid instrument here (it lays on the nearest in view while the policy's yaw follows another target: angle at fire 12–26°). Immobility alone is not why the player is spared: idle training-style tanks under 100 m are laid on and fired at like moving ones.
