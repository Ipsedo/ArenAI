# train_583_ppo_liquid — analysis at 111 k (running)

| | |
|---|---|
| agent | ppo_liquid, 32 tanks, sides 500–1000 |
| launch → last row | 2026-12-19 01:22 → 07:01, running |
| final index | 111 k (save_4 written) |
| throughput | 19.7 k index/h, 630 k tank-steps/h (582: 20.4 k / 654 k) |
| effective commit | `fa3d7ede`, high confidence: clean tree, binary built 01:22:08, config identical to 582 |

## What this run tests

Single variable against 582 (`952d78a9`): the training potential becomes
$\Phi = \Phi_{aim} + \Phi_{dist}$, $\Phi_{dist} = -|d - 50|/250$, $d$ = distance (m) to the aim term's nearest living
enemy, shaped as $\gamma \Phi' - \Phi$. Hypothesis (commit message): approach is never sampled nor credited in 582
(tanks at 0.9–1.3 m/s, nearest enemy 70–126 m); paying each step toward 50 m makes tanks close in.

## CSV reading (14 k slices, 583 vs 582 at equal index)

| index | phi_dist 583 | phi 583 / 582 | miss 583 / 582 (m) | hit 583 / 582 | kill 583 / 582 |
|---|---|---|---|---|---|
| 0–14 k | −0.216 | −0.482 / −0.485 | 78.3 / 78.1 | 0.0048 / 0.0055 | 0 / 0 |
| 42–56 k | −0.217 | −0.448 / −0.474 | 67.5 / 77.3 | 0.0041 / 0.0057 | 0 / 0 |
| 70–84 k | −0.212 | −0.437 / −0.469 | 66.0 / 74.5 | 0.0057 / 0.0059 | 0 / 0.004 |
| 98–111 k | −0.219 | −0.429 / −0.464 | 67.7 / 70.5 | 0.0050 / 0.0067 | 0 / 0.004 |

- $\Phi_{dist}$ flat at −0.212 to −0.219 from 5 k to 111 k: mean $|d - 50| \approx 54$ m, no approach in the mean.
  Row 0 reads −0.156 (window not filled: spawn-time distances); the drop to −0.22 by ≈ 5 k is window filling, not read.
- phi_dist_share 0.10 → 0.12; phi_share 0.55 (582: 0.95–0.92): the distance term takes reward variance, the aim
  term less.
- Aim potential rises faster than 582 (−0.429 vs −0.464 at 98–111 k); miss falls 78 → 66 m by 50 k then flat
  (582 reaches 70 m at 98 k).
- hit flat 0.004–0.006, kill 0 over 111 k (582: first kill 63–72 k, ≤ 0.011/ep). ep 6.1–6.5 s, s ≈ 4.0 s,
  dry 0.49 → 0.57 as in 582.
- Hc 0.09 → −0.83 (target −1), α all decaying, kl 0.004 → 0.033, clip 0.07 → 0.30, skip from 90 k (0.007).

## Diagnosis

- Established: the distance potential has not moved the mean distance to the nearest enemy over 111 k
  ($\Phi_{dist}$ flat, ±0.004).
- Within noise: hit and kill below 582 (counts too small; 16-episode window).
- Undecided: faster aim potential and lower miss than 582 — the distance term changes the reward scale and the
  critic target, so a gain on aim is not attributable to approach; the CSV holds no speed or heading.
- Undecided: whether tanks move at all now. $\Phi_{dist}$ is a population mean over a long window; a few tanks
  approaching would not show.

## Options (no decision)

1. Continue; probe save_4 with the approach probe of 582 (fire blocked beyond 100 m, cos > 0.7 toward the nearest
   enemy, speed) against save_0. Prediction if the potential works: cos > 0.7 share and median speed above 582's
   0.27 / 0.9–1.3 m/s.
2. Stop: $\Phi_{dist}$ flat at 111 k says the step credit $\gamma\Phi' - \Phi$ at ≈ 1 m/s (≈ 4·10⁻⁴ per decision)
   is not enough to make approach sampled.

Markers: $\Phi_{dist}$ above −0.20 for 15 k; first kill; skip growth (KL regime) past 0.05.
