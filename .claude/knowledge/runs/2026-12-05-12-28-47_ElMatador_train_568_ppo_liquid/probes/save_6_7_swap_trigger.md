# Run 568, save_6 / save_7 — swap probes and trigger timeline s3–s7 (side 500)

| field | value |
|---|---|
| saves | save_6 (162 k), save_7 (189 k); bin 1 (334–445) opened ≈ 130–135 k, teacher share of bin 1 0.33–0.73 over 150–210 k |
| binary | `build/arenai_agent/arenai_agent_probe` at `e79a8768`, no inference diff vs `801b4d17` |
| setup | side 500, 4 episodes, 32 tanks, stochastic, economy 10 / 2 / 30, CUDA, GPU shared with training 568; 2026-12-05 18:51–18:54 |
| question | the developer: CSV `Hd` falls 0.674 → 0.604 over 135–210 k — is the trigger becoming selective? Prediction written before: selective ⟹ p_fire aligned / off-axis well above 1.2 with p_zoom ≈ 0.6; else the zoom drives `Hd` (p_zoom → 0.7) |

## Trigger (armed decisions, step ≥ 10; aligned = best target < 5°, off-axis ≥ 20°)

| save | p_fire 0–5° | 5–10° | 10–20° | 20–45° | 45–180° | ratio aligned / off (per-episode) | det. p>0.5 aligned / off | p_zoom |
|---|---|---|---|---|---|---|---|---|
| s3 | 0.63 | 0.61 | 0.59 | 0.61 | 0.60 | 1.03 ± 0.01 | 1.00 / 0.99 | 0.55 |
| s4 | 0.66 | 0.61 | 0.59 | 0.60 | 0.60 | 1.08 ± 0.02 | 0.96 / 0.87 | 0.59 |
| s5 | 0.71 | 0.65 | 0.61 | 0.61 | 0.61 | 1.17 ± 0.03 | 0.98 / 0.76 | 0.60 |
| s6 | 0.70 | 0.61 | 0.60 | 0.57 | 0.59 | **1.22 ± 0.07** | 0.92 / **0.65** | 0.60 |
| s7 | 0.72 | 0.66 | 0.67 | 0.63 | 0.64 | 1.17 ± 0.15 | 0.94 / 0.80 | 0.71 |

n aligned 1.7–2.0 k, off-axis 380–540 per save. (The < 40 m « p_al » of the skill has n ≤ 14 at side 500: not used.)

- **The `Hd` drop is the zoom, not the trigger.** $H_b(0.71) = 0.602$ nats = CSV `Hd` 0.604 at 195–210 k; p_zoom
  0.60 → 0.71 between s6 and s7 is where `Hd` breaks (0.658 → 0.604). Prediction « else » met.
- Trigger: weak selectivity emerging s3 → s6 (ratio 1.03 → 1.22, deterministic off-axis firing 0.99 → 0.65),
  then s7 back to 1.17 with the whole profile shifted up (+0.04 off-axis). Far from 567's late trigger
  (off-axis det. 0.27 at s7, sides 250 / 444 — different side, not comparable at equal side).

## Swap (s5–s7; s3–s5 in [save_4_5_swap](save_4_5_swap.md))

| metric | s5 as is / swap | s6 as is / swap | s7 as is / swap |
|---|---|---|---|
| turret<5° | 0.64 ± 0.04 / 0.59 ± 0.07 | 0.67 ± 0.04 / 0.65 ± 0.02 | 0.69 ± 0.04 / 0.66 ± 0.07 |
| one sign μ canon_x | 0.58 / 0.58 | 0.58 / 0.58 | 0.58 / 0.60 |
| median σ canon_x | 0.066 / 0.068 | 0.067 / 0.074 | 0.056 / 0.058 |
| hit/shell | 0.26 / 0.21 | 0.26 / 0.25 | 0.29 / 0.26 |

Nearest enemy < 60 m: gun within 5° (per-episode mean ± sd) / gun > 90° off:

| save | 568 as is | 568 swap | 567 as is | 567 swap |
|---|---|---|---|---|
| s3 | 0.22 ± 0.08 / 0.45 | 0.37 ± 0.04 / 0.38 | 0.23 ± 0.09 / 0.35 | 0.26 ± 0.11 / 0.34 |
| s4 | 0.48 ± 0.07 / 0.18 | 0.37 ± 0.12 / 0.41 | | |
| s5 | 0.39 ± 0.08 / 0.28 | 0.30 ± 0.07 / 0.42 | | |
| s6 | 0.43 ± 0.11 / 0.36 | 0.28 ± 0.05 / 0.41 | | |
| s7 | **0.46 ± 0.05** / 0.31 | 0.31 ± 0.06 / 0.46 | 567 s32: 0.30 ± 0.06 / 0.27 | 0.28 ± 0.03 / 0.35 |

- Plan rule on the global turret<5°: Δ −0.02 / −0.03 at s6 / s7 ⟹ **not read** (rule not met).
- **Lead, not established**: at < 60 m the as-is share rises s3 → s4 (0.22 → 0.48) and stays 0.39–0.48, while the
  swapped share stays 0.28–0.37; Δ −0.09 to −0.15 at s4–s7 (same sign 4 saves), > 90° off +0.06 to +0.23. At s7 the
  per-episode ranges do not overlap (0.40–0.51 vs 0.24–0.39). 567 shows no such Δ at s3 or s32. Caveats: one seed,
  4 episodes, swapped behaviour changes the population of close encounters; Δ ≈ 1.9 combined sd at s7.
- Mechanism if true: close enemies (< 60 m) leave the 79° vision field often; a turret turning toward them from the
  panorama is exactly the one-step credit of $cF$ — panorama read at short range only.

## Next (options)

- Cheap confirmation of the < 60 m lead: same swap at s7 with 16 episodes (≈ 3 min per pass) to bring the
  per-episode sd down ×2; prediction if read: Δ < −0.10 beyond 2 sd; if not: Δ → 0.
- Plan decision point unchanged (save ≈ 25: swap + bearing decoding + game match).

## Confirmation at s7, 16 episodes (2026-12-05 18:57–19:03, same setup, files `save_7_side500_ep16[_swappano]`)

Prediction written before: read at short range ⟹ < 60 m Δ < −0.10 beyond 2 sd; not read ⟹ Δ → 0.
± = per-episode sd (16 episodes); se of Δ from the two per-episode sds.

| band (nearest enemy) | as is | swap | Δ | Δ / se |
|---|---|---|---|---|
| < 60 m: gun < 5° | 0.374 ± 0.118 | 0.339 ± 0.105 | −0.036 | −0.9 |
| 60–100 m: gun < 5° | 0.278 ± 0.048 | 0.225 ± 0.058 | −0.053 | −2.8 |
| 100–200 m: gun < 5° | 0.159 ± 0.103 | 0.114 ± 0.109 | −0.046 | −1.2 |
| turret<5° (best target) | 0.674 ± 0.058 | 0.622 ± 0.056 | −0.052 | −2.6 |

- **< 60 m lead refuted**: Δ −0.036 (0.9 se); the 4-episode Δ −0.15 was sampling noise (per-episode sd 0.12, not 0.05).
- A small uniform swap effect (≈ −0.05 on turret<5° and 60–100 m, ≈ 2.7 se) is resolved with 16 episodes. It is the
  same size as 567's 4-episode Δ (−0.06 at s3, −0.05 at s32), so it is not attributable to the shaping change;
  measuring it in 567 with 16 episodes would tell whether both runs read the panorama weakly.
- Verdict at s7: no panorama reading specific to 568.
