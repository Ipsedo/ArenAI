# train_562_ppo_liquid — CSV analysis at 334 k

## Header

- Agent `ppo_liquid`, ElMatador, launch 2026-12-01 00:47 → last row 07:16, **running**, index 334 k, D 800 (since 328 k).
- Throughput 51.5 k steps/h, 1.65 M tank-steps/h (32 tanks).
- Effective commit `48b3ac5f` (high confidence): clean tree, binary mtime 00:47:16 = launch, no commit after launch.

## What this run tests

Two changes vs 561 (`bff34760`), **confounded**:

1. Reward: hit-probability potential (ShellTrajectory, 10° dispersion, product over enemies) replaced by a scale-free aim potential (`68293724` + knee fix `f2d8f44e`): max over enemies in line of sight of $q = \tfrac12\,[\,p(|\Delta\psi|) + p(|\Delta\theta|)\,]$, $p(e) = 1 - \frac{\ln(1+e/\kappa)}{\ln(1+\pi/\kappa)}$, $\kappa = 15°$, $\Delta\psi,\Delta\theta$ = yaw / elevation error of the gun axis against the low-arc firing solution.
2. Network: panorama encoder trained end to end at 1024×64 (`c479beec`), one more conv block (`[64,64]`), auxiliary mask learner removed (`mask_loss` column gone).

`r` is not comparable to 561/557 (potential redefined). No single-variable reading is possible.

## CSV reading (equal D; D milestones identical in 557, 561, 562 up to D 800)

| D | measure | 562 | 561 | 557 |
|---|---|---|---|---|
| 500 | hit | 0.139 | 0.133 | **0.177** |
| 500 | fire | 1.34 | **1.82** | 1.66 |
| 750 | hit | 0.178 | 0.188 | **0.219** |
| 750 | fire | 0.69 | **0.72** | 0.59 |
| 750 | miss (m) | 70.0 | 63.6 | **63.4** |
| 800 | hit | 0.172 (7 rows) | **0.235** | 0.228 |
| 800 | miss (m) | 69.6 | **56.4** | 63.2 |
| 800 | Hd | 0.277 | 0.360 | 0.312 |

- Curriculum: same pace as 561/557 up to D 800 (328 k) — the curriculum does not discriminate them so far.
- Fire rate lower than 561 from D 300 to D 600 (1.05–1.37 vs 1.65–1.96), converges at D 650–750.
- hit ≈ 561 up to D 700 (within noise), below at D 800 (0.17 vs 0.23, only 7 rows).
- miss grows with D (55 m at D 500 → 70 m at D 750–800) like 557; 561 turned down to 56 m at D 800.
- ev 0.69–0.73 from D 600: critic healthy. Hc −0.38…−0.58, α all at 1.0–2.5e-4, declining like the refs; no KL regime (skip ≤ 0.027).

## Diagnosis

- Established: no instability (ev, kl, skip, Hc in the refs' range); curriculum pace identical to refs.
- Within noise: hit vs 561 up to D 750.
- Undecided: the D 800 hit/miss gap (7 rows, first 6 k steps at D 800 — the refs' D 800 means cover 37 k); whether the lower early fire rate is a more selective or a weaker trigger (CSV blind to selectivity).

## Options and markers

- Probe save_11/12 (`probe-checkpoint`): trigger selectivity (p_al / p_off), gun elevation (« canon bas » check), σ — evaluator for "lower fire = selective".
- Marker: hit and miss at D 850–900 (refs: 561 hit 0.23, miss 51 m; 557 hit 0.24–0.25, miss 65 m). If 562 stays ≤ 0.18 with miss ≥ 68 m at D 900, the confounded package underperforms 561 on train rules.
- Verdict only through `game-match` against 561 s21/s33.
