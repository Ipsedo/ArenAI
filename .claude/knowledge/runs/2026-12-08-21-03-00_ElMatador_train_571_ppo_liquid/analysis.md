# train_571_ppo_liquid — CSV analysis at 280 k

| | |
|---|---|
| agent | ppo_liquid, 32 tanks |
| launch → last row | 2026-12-08 21:03 → 2026-12-09 06:44, **running** |
| final index | 280 k (save_10), 28.8 k steps/h |
| effective commit | `b38d906d` feat(agent): cubic aim response — high confidence (clean tree at launch, binary built 21:03:00, 2 min after the commit, config = defaults) |

## What this run tests

570 + cubic aim response $j = a^3$ on canon_x / canon_y in `TorchAction::to_actions()` (single
variable; config identical to 570; the long commit list of the script's diff is history
re-merged on master, the only training-path change is `torch_types.cpp`). Plan protocol E5
(validated 2026-12-08): decision at save 36 on true-geometry probes (gun yaw motion < 1.2° per
decision **and** both errors within 1° on > 0.25 at 60–100 m ⟹ confirmed; ≥ 2° and ≤ 0.15 ⟹
refuted), early stop if curriculum or hit collapses against 570 at equal index (read at save 19).

## CSV reading (train rules, equal index vs 570)

| index | hit 570 / 571 | kill/ep 570 / 571 | side 570 / 571 | Hc 570 / 571 | skip 570 / 571 |
|---|---|---|---|---|---|
| 0–40 k | **0.164** / 0.077 | **3.8** / 1.3 | 290 / 290 | +0.04 / +0.08 | 0 / 0 |
| 40–80 k | **0.265** / 0.136 | **8.8** / 3.5 | 289 / 285 | −0.02 / +0.10 | 0 / 0 |
| 80–120 k | **0.324** / 0.204 | **13.3** / 6.4 | 283 / 294 | −0.15 / +0.11 | 0 / 0 |
| 120–160 k | **0.349** / 0.242 | **15.9** / 8.8 | 286 / 290 | −0.37 / +0.02 | 0.012 / 0 |
| 160–200 k | 0.325 / 0.284 | 13.6 / 11.5 | 337 / 298 | −0.34 / −0.04 | 0.035 / 0.005 |
| 200–240 k | 0.335 / 0.322 | 13.7 / **14.7** | 354 / 291 | −0.31 / −0.11 | 0.041 / 0.009 |
| 240–280 k | 0.333 / 0.334 | 13.3 / **16.4** | 360 / 318 | −0.27 / −0.27 | 0.025 / 0.021 |

- Bin 1 opens at 261 k (570 164 k, 568 135 k, 567 105 k): ≈ 97 k behind 570. Seed spread
  measured in the lineage: 84 k at D 300 (564 vs 565) ⟹ delay at the edge of the noise floor,
  one seed.
- Learning is slower from the start (hit 0.077 vs 0.164 at 0–40 k) and catches 570's bin-0
  plateau (0.33) at ≈ 250 k instead of ≈ 100 k. Not a collapse: early-stop condition not met.
- Hc stays positive ≈ 100 k longer than 570 (α at floor from 146 k in both): sampled σ of the
  aim heads can stay wide since $a^3$ attenuates its effect.
- miss 1–2 m above 570 at equal hit level (20.5–22.5 vs 19–20.7) — within window sd.
- Break at ≈ 240–260 k: skip 0.005 → 0.038, kl 0.022 → 0.031, Hc −0.11 → −0.29, Hd 0.60 → 0.51,
  bin 1 opens, miss rises 20.7 → 23 m (larger sides). Same KL regime 570 entered at 120–160 k.

## Diagnosis

- Established: the cubic response delays learning (≈ 80–100 k at equal hit), consistent with the
  mechanism — with $\sigma = 0.3$ at init, $\mathbb E|a^3| \ll \mathbb E|a|$: the turret explores
  far less in rotation, so the search of a target in early training is slower.
- Undecided: whether the gun settles (the problem under test). The CSV holds no gun-motion or
  fine-error column; decision only at save 36 through the E5 true-geometry probe. Nothing read
  at 280 k bears on it.
- Within noise: kill/ep above 570 at 200–280 k (side smaller: 291–318 vs 354–360 ⟹ confounded by
  side).

## Options and markers

- Early probe at save 10 (true-geometry throw-away build, side 500, 8 episodes) for a first read
  of gun yaw motion and within-1° share vs 570 at a comparable stage (570 save 4–6 on the same
  instrument would be needed: 570's E5 references are at save 36). Launch ⟹ G7.
- Marker save 19 (≈ 515 k): bin 2 open? hit vs 570 at equal side; early stop only on collapse.
- Marker save 36: E5 decision.
