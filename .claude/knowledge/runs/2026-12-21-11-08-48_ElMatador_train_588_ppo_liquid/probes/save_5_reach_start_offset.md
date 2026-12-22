# train_588 save_5 — does the aim help reach the policy, where do the hits come from, does the noise unsettle the gun

Run 588 (`d7bac787`), save_5 (135 k), read 2026-12-22 19:30–19:50. Probe binary of 2026-12-22 18:37 (commit
`8676122c`; inference diff against the run: the shot-pairing refactor `742a9431` and the per-tank reserve draw
`6eac9b9f`, neither reaches the network, the distributions or the observation). 32 tanks, 10 shells for all, sides
550 / 1000. No training on the GPU.

| export | spawn | mode | episodes |
|---|---|---|---|
| `save_5_side{550,1000}_built_32ep` (2026-12-21) | game's, gun north | sampled | 32 |
| `save_5_side{550,1000}_laid_drawn_16ep` | training's drawn lay offsets | sampled | 16 |
| `save_5_side{550,1000}_laid_drawn_16ep_det` | training's drawn lay offsets | deterministic | 16 |

## 1. The critic has not absorbed the aim potential

`rl-hypothesis/scripts/potential_absorption.py`, built exports. $G = G_E - \Phi/s$ exactly ($s = 1.743$); with
$V = V_0 + b\,(-\Phi/s)$, $b = 1$ is a potential fully absorbed, $b = 0$ ignored. On tanks dry for 20+ decisions
(no hit possible, $G_E \approx 0$):

| side | n | $b$ (slope of $V$) | $1 - b$ (slope of $G - V$) | slope of $G_E$ (confound) | mean $V$ / mean $G$ |
|---|---|---|---|---|---|
| 550 | 29 665 | −0.036 ± 0.031 | 1.058 ± 0.031 | +0.022 ± 0.037 | 0.246 / 0.246 |
| 1000 | 21 657 | −0.042 ± 0.035 | 0.903 ± 0.067 | −0.139 ± 0.047 | 0.268 / 0.267 |

Identity check (oracle critic without potential) 1.000; shuffled placebo −0.002 ± 0.008 / +0.033 ± 0.008. The
critic carries the potential's mean payoff and none of its dependence on the gun's angle. On armed rows the
reading is confounded (the events return falls with $-\Phi/s$: −2.54 / −1.35) and is not used. The critic explains
0.10 ± 0.07 / −0.09 ± 0.11 of the variance of the discounted return of dry tanks, under a spawn it was not
trained on.

`rl-hypothesis/scripts/turret_push.py`, same exports: correlation between the GAE advantage and the sampled turret
noise counted toward the nearest enemy, by yaw off it (< 2° … > 90°): side 550 0.017 / 0.017 / 0.015 / 0.048 /
0.036 / 0.008 / 0.014 (se 0.005–0.024), side 1000 −0.033 / 0.008 / 0.017 / 0.074 / 0.042 / 0.041 / 0.022
(se 0.007–0.021); placebo within ±0.05. The push toward the target exists and is at most 0.07.

## 2. Hits and gun path by the gun's starting offset

`probe-checkpoint/scripts/start_offset_reading.py`, laid_drawn exports, sampled. Bucket = yaw off the nearest enemy
at decision 0 (the lay offset is not exported).

| start off | share 550 / 1000 | hits per tank-episode 550 | 1000 | median yaw at 0 → 1.5 s, 550 | 1000 |
|---|---|---|---|---|---|
| < 1° | 0.29 / 0.21 | 8.12 ± 0.38 | 6.40 ± 0.60 | 0.3 → 1.7° | 0.3 → 1.9° |
| 1–3° | 0.11 / 0.08 | 7.00 ± 0.65 | 3.42 ± 0.96 | 1.6 → 1.9° | 1.7 → 3.2° |
| 3–10° | 0.12 / 0.11 | 7.50 ± 0.52 | 3.46 ± 0.83 | 6.0 → 2.2° | 6.0 → 3.1° |
| 10–30° | 0.13 / 0.15 | 5.41 ± 0.58 | 2.26 ± 0.61 | 18.0 → 3.3° | 16.8 → 17.7° |
| 30–90° | 0.16 / 0.21 | 1.98 ± 0.39 | 0.81 ± 0.28 | 59.3 → 58.8° | 54.9 → 56.4° |
| ≥ 90° | 0.18 / 0.25 | 2.78 ± 0.68 | 1.02 ± 0.19 | 135.7 → 131.8° | 137.1 → 133.8° |

Hits per tank-episode 5.58 / 2.72, hit per shell 0.291 / 0.179. Tanks born under 3° hold 0.55 / 0.58 of the hits;
tanks born at 30° or more, 0.34 / 0.46 of the tanks, hold 0.15 / 0.15. Fresh network under the same spawn
(582 save_0, other world): 0.97 / 1.08 / 0.60 / 0.26 / 0.20 / 0.25 at side 550.

Finer buckets, the three exports of a side pooled, median yaw at 0 → 1.5 s and share of guns that halved it:

| start off | side 550 | side 1000 |
|---|---|---|
| 5–10° | 7.5 → 2.4°, 0.64 | 7.1 → 2.8°, 0.53 |
| 10–20° | 15.1 → 2.4°, 0.73 | 15.4 → 11.0°, 0.44 |
| 20–30° | 24.0 → 16.8°, 0.45 | 24.9 → 23.8°, 0.31 |
| 30–40° | 35.5 → 37.6°, 0.20 | 33.8 → 35.3°, 0.17 |
| 40–50° | 45.6 → 47.5°, 0.07 | 44.5 → 47.1°, 0.07 |
| 60–90° | 75.5 → 75.0°, 0.03 | 74.1 → 74.3°, 0.03 |
| > 90° | 135.4 → 132.9°, 0.03 | 132.0 → 131.4°, 0.03 |

Under the game's spawn (built exports, side 550) 0.79 of the tanks start at 30° or more.

## 3. Sampled against deterministic gun

Same reading, laid_drawn, decisions 0.5–2.0 s:

| | side 550 sampled | deterministic | side 1000 sampled | deterministic |
|---|---|---|---|---|
| within 1° | 0.155 | 0.171 | 0.099 | 0.126 |
| within 3° | 0.409 | 0.445 | 0.247 | 0.294 |
| guns born < 1°, within 1° at 1.5 s | 0.32 | 0.35 | 0.27 | 0.31 |
| hit per shell | 0.291 | 0.303 | 0.179 | 0.222 |

`--deterministic` also plays the trigger at p > 0.5; no option plays the gun at its mean alone. A gun born within
1° (median 0.3°) is at 2.3–3.6° after 0.5 s in both modes.

## Conclusions

- Refuted: « the aim shaping cancels itself in the critic » ($b$ −0.04 ± 0.03 against 1).
- Refuted as stated: « training's hits come from the born-laid guns, not from aiming »: guns born 3–30° off close
  on the target at side 550 and hit 5.4–7.5 per tank-episode; hits fall 3–8× for guns born at 30° or more.
- Refuted: « the sampling noise keeps the gun from settling »: +0.02–0.03 within 1° without it.
- Established on this save: the turret does not turn to an enemy that starts beyond 30–40° (beyond 20° at side
  1000), sampled or deterministic, laid or built spawn; the advantage's push toward it is 0.01–0.04.
- Not measured: whether the actor's features hold the bearing of such an enemy.
