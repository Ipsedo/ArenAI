# train_564_ppo_liquid — CSV analysis at 227 k (running)

## Header

| | |
|---|---|
| agent | ppo_liquid, 32 tanks |
| launch → last row | 2026-12-01 23:57 → 2026-12-02 07:10, running |
| final index | 227 k (save_8), D 350 |
| throughput | 31.4 k steps/h, 1.00 M tank-steps/h |
| effective commit | `fe4dd322`, high confidence: clean tree, `cmake-build-release` binary mtime 23:57:05 = launch, no commit after |

## What this run tests

Three changes vs 563 (`1d503c93..fe4dd322`), **confounded**; the developer declared the run not
comparable to previous runs (2026-12-02, « il n'est pas comparable aux précédents »):

1. `55078d56` game shell rule in training: a dry tank stays alive and targetable, no refill, no
   teleport, no empty-reserve penalty; episode ends when no living tank is armed and no shell flies
   (living tanks truncated). New columns `ep`, `dry`; `s` CSV-only.
2. `235b7f9a` spaced spawn: dart throwing, min distance $0.6\sqrt{wh/N}$.
3. `1e4321f8` `gae_lambda` 0.8 → 0.95.

Aim potential on the nearest enemy in sight (563) and panorama encoder end to end (562) kept.

Structural consequence (code): `max_episode_steps` 5400 (540 s) vs `ep` ≈ 24–32 s ⟹ every
episode ends on the all-dry rule. Curriculum rule unchanged: on 8 probe episodes at the upper
bound, $D \mathrel{+}= 50$ iff $\rho = \frac{\sum \text{kills}}{\sum \text{tanks}} > 0.5$,
$D \mathrel{-}= 50$ iff $\rho < 0.3$. With 10 shells per tank and no refill, $\rho$ is bounded by
the shell budget.

## CSV reading

D milestones: D 250 → 300 at 148 k, 300 → 350 at 220 k.

| window | D | hit | kill / ep | $\rho$ ≈ kill/32 | fire | dry | ep (s) | miss (m) |
|---|---|---|---|---|---|---|---|---|
| 0–23 k | 250 | 0.12 | 1.5 | 0.05 | 0.59 | 0.83 | 24.1 | 20.3 |
| 68–91 k | 250 | 0.29 | 11.6 | 0.36 | 0.96 | 0.76 | 27.9 | 19.0 |
| 120–135 k | 250 | 0.33 | 14.9 | 0.47 | 1.06 | 0.72 | 30.5 | 18.6 |
| 160–175 k | 300 | 0.33 | 14.2 | 0.44 | 0.95 | 0.74 | 29.3 | 19.6 |
| 205–220 k | 300 | 0.35 | 15.7 | 0.49 | 0.98 | 0.73 | 31.5 | 19.1 |
| 220–235 k | 350 | 0.35 | 16.0 | 0.50 | 1.07 | 0.68 | 29.8 | 19.3 |

Breaks (cross_windows at 150 k and 205 k):

- **~150 k (D 250 → 300)**: `kl` 0.016 → 0.019 → 0.026 (180 k), `skip` leaves 0 (0.002 → 0.024
  at 195–210 k), `clip` 0.165 → 0.21, `Hc` −0.09 → −0.24 (165–195 k), `Hd` 0.60 → 0.56. All α
  reach their floor $10^{-4}$ between 173 k and 188 k. `hit`, `kill` dip within sd at 150–165 k
  then recover; `ev` flat 0.83–0.86.
- **~205 k**: `Hc` continues −0.27 → −0.36, `skip` 0.022 → 0.035, `kl` 0.028 (target 0.05);
  `hit` 0.343 → 0.351 and `kill` 15.2 → 16.0 still rising (within 1–2 sd); `dry` 0.73 → 0.68
  (sd 0.09, within noise).
- Flat: `miss` ≈ 19 m from 20 k on, `aim_p` 0.196 → 0.203 (sd 0.004), `ev` 0.82–0.86, `v`.

## Diagnosis

Established:
- Episodes end on the all-dry rule at ≈ 30 s; ≈ 70 % of living tank-decisions are taken with an
  empty reserve (`dry` 0.68–0.77 from 50 k on). The reserve is spent early relative to episode end.
- Curriculum near stall: $\rho$ hovers at 0.44–0.50 against the 0.5 threshold from 120 k on;
  D advanced twice in 227 k. The pace is set by $\rho$ vs threshold under a fixed 10-shell budget.
- Credit/hit learning still progressing at 227 k: hit 0.12 → 0.35, kill/ep 1.5 → 16, monotone
  within sd after 110 k, no regression at the D steps.
- Entropy regulation is off: α at floor $10^{-4}$ since ≈ 180 k, `Hc` falls freely (−0.36, target
  −1), co-moving with `kl`, `clip`, `skip` rising. Not yet a KL regime (`kl` 0.028 < 0.05, skip
  3.5 %).

Within noise: `dry` decrease after 205 k; `aim_p` drift.

Undecided (CSV blind): trigger selectivity, whether the reserve is dumped at spawn (fire is blind
to the dump), whether the turret still sweeps (562/563 finding). Needs probe / game match.

## Options (no decision)

- Probe save_8 (`probe-checkpoint`, G7): trigger selectivity, dump at start, turret sweep sign
  share vs 563 s15 (0.86–0.91). Prediction if spaced spawn helps aiming: sweep share drops,
  gun-within-5° rises.
- Game match save_8 (`game-match`, G7): the only verdict; spawn and shell rule now match the game,
  so train `hit`/`kill` should track game numbers more closely than before — check that.
- Markers: $\rho$ vs 0.5 at D 350 (stall if D 350 holds > 100 k); `skip` > 0.1 or `kl` ≥ 0.05 =
  KL regime; `Hc` slope after α floor; `hit` plateau.
