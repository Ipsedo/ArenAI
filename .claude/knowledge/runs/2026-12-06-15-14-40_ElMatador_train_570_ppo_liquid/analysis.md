# train_570_ppo_liquid — CSV analysis at 75 k (running)

- Agent ppo_liquid, ElMatador, launched 2026-12-06 15:14, last row 18:00, index 75 k, 27 k steps/h, 32 tanks.
- Effective commit `37d5f521` (high confidence: clean tree, binary mtime 15:14:40 = launch, config `aim_shaping_scale` 1 = default).
- Curriculum: bin 0 only (side 250–334) to 75 k; bin 1 not open.

## What this run tests
568 (`801b4d17`) + `aim_shaping_scale` 100 → 1. The 569 change (credit to aim heads only) is reverted in `66b53bac`;
code diff 801b4d17..37d5f521 in `arenai_agent/src`, `arenai_model`, `arenai_core` = the scale default only ⟹ single variable vs 568.

## CSV reading (means per 15 k window, bin 0, side ≈ 285–295 in all four runs)

| index | run | hit | kill/ep | fire | dry | Hc | kl | skip | α canon_x |
|---|---|---|---|---|---|---|---|---|---|
| 30–45 k | 567 | 0.201 | 5.3 | 0.68 | 0.82 | −0.002 | 0.011 | 0 | 5.6e-4 |
| | 568 | 0.284 | 11.5 | 1.09 | 0.70 | −0.194 | 0.029 | 0.041 | 6.6e-4 |
| | 570 | 0.232 | 6.9 | 0.85 | 0.78 | 0.021 | 0.011 | 0 | 5.6e-4 |
| 60–76 k | 567 | 0.261 | 8.9 | 0.91 | 0.76 | −0.087 | 0.016 | 0.0002 | 3.7e-4 |
| | 568 | 0.316 | 14.5 | 1.09 | 0.71 | −0.339 | 0.035 | 0.070 | 5.7e-4 |
| | 570 | 0.276 | 9.5 | 1.03 | 0.73 | −0.056 | 0.014 | 0 | 3.6e-4 |

Breaks: Hc 0.05 → −0.09 from ≈ 60 k (567 has the same descent at the same index); otherwise smooth (hit, kill rising; miss flat 20 m from 45 k).

## Diagnosis
- Established: every c = 100 signature of 568 is gone — no KL regime (skip 0 vs 0.04–0.07), Hc and α canon_x on 567's trajectory (no turret entropy pushed under target). At c = 1 the shaping is near-inert on the optimisation statistics.
- Within one seed: hit/kill sit between 567 and 568, closer to 567 (kill/ep 9.5 vs 8.9 / 14.5 at 60–76 k).
- Sweep (probe s2, see probes/save_2.md): absent at 54 k (one-sign 0.58 vs 568 0.55). Before the probe: 567 (no shaping) swept weakly from s7 (one-sign 0.65 / 0.62) to s25 (0.70–0.76); 568 (c 100) never (0.58–0.61). Prediction from the CSV likeness to 567: sweep comes back with side/D, not visible yet at bin 0.

## Options / markers
- Probe 570 s2 (≈ 55 k) side 500 vs 568 s2: sweep one-sign share, turret<5°, turret σ. If c = 1 lost the anti-sweep effect: one-sign ≥ 0.65 and turret σ ≫ 568's (0.07 at s3); if not: ≈ 0.58–0.61.
- CSV: bin 1 opening index vs 568 135 k / 567 105 k; skip and α canon_x staying at 567 levels.
