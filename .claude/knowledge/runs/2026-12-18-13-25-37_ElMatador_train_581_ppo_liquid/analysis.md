# train_581_ppo_liquid — analysis at 40 k (2026-12-18 14:27)

## Header

| | |
|---|---|
| agent | ppo_liquid |
| launch → last row | 2026-12-18 13:25 → 14:27, running |
| final index | 40.5 k (save_1) |
| throughput | 39.5 k index/h, 0.63 M tank-steps/h (16 tanks) |
| effective commit | `965f9d26` (high confidence): binary mtime 13:25:36, commits after it (`81c34eae`, `ffca8094`) are docs only; `config.json` matches D1/D2 (16 tanks, side 500–1000) |
| projected end | save_72 = 1.94 M index ≈ 49 h ⟹ 2026-12-20 ≈ 14:40 (the plan's gate assumed 28–32 h at 60–70 k index/h) |

## What this run tests

Idea A (plan `2026-12-18_train-in-game-world.md`, gate T): 16 tanks, spawn side $\mathcal{U}[500, 1000]$ per episode,
spawn curriculum removed. Confounded by the developer's imposition (C1): count, sides and curriculum removal together.
Agent options as 580. Reference: 570 save_36 in game match; 580's curves as indicators only (580 starts at side
≈ 290 through its curriculum).

## CSV reading, 0–40 k

| 10 k bin | hit 581 | hit 580 | kill/ep 581 | kill/ep 580 | miss (m) 581 | miss 580 | side 581 | side 580 |
|---|---|---|---|---|---|---|---|---|
| 0–10 k | 0.0018 | 0.075 | 0 | 0.59 | 123 | 25.6 | 715 | 292 |
| 10–20 k | 0.0007 | 0.155 | 0 | 2.74 | 120 | 21.9 | 750 | 284 |
| 20–30 k | 0.0007 | 0.207 | 0 | 5.54 | 116 | 21.1 | 783 | 303 |
| 30–40 k | 0.0006 | 0.233 | 0 | 7.19 | 113 | 21.3 | 725 | 278 |

Equal tank-steps: 581 at 40 k ≈ 580 at 20 k (580: hit 0.155–0.207, kill/ep 2.7–5.5).

Cross windows at the 25 k break (15 k windows, −5–10 k / 10–25 k / 25–40 k):

- aim potential `phi` −0.477 ± 0.005 → −0.457 ± 0.009 → −0.421 ± 0.009: rising, beyond sd;
- `miss` 123 ± 3 → 119 ± 2 → 114 ± 1 m: falling;
- `hit` 0.0018 ± 0.0010 → 0.0007 ± 0.0004 → 0.0007 ± 0.0004; `r_hit` 1.7e-4 → 1.0e-4 → 4.7e-5 (long window, lagging);
- `Hc` 0.117 → 0.085 → −0.046 ± 0.066, last row −0.153; `kl` 2.3e-3 → 3.8e-3, `clip` 0.031 → 0.054, `skip` 0;
- `fire` 1.5–1.9 /s, `dry` 0.47–0.53, `ep` 5.2–6.2, `ev` 0.65 → 0.72, `Hd` 0.69 flat; α all decay together from 1e-3
  to 7.3e-4.

## Diagnosis

Established:

- No kill in 40 k (every 16-episode window at 0); hit/shot 4–20× below its first 10 k and ≈ 300× below 580 at equal
  tank-steps.
- Throughput 39.5 k index/h, below the plan's 60–70 k: the stopping point save_72 is ≈ 49 h, not 28–32 h.

Within noise / lead only:

- Aim improves (`phi` ↑, `miss` ↓ 11 m) while hit does not: the agent turns towards enemies without landing shells;
  mean miss 112 m on sides 500–1000.
- `Hc` falls after 25 k with `kl` and `clip` rising, no `skip`: continuous σ narrowing, not the KL regime.
- Hit falling from its first 10 k: 0–10 k hits are few (sd ≈ half the mean); a sparse-sample artefact cannot be
  excluded.

Undecided: whether this is the slow start the plan expected (566 lost ≈ 80 k without curriculum) or no take-off. The
CSV cannot say whether the trigger is selective or shells go into the void (probe).

## Options (no decision)

- Keep running, no early stop (gate T). Fast evaluator: the CSV at 80–120 k (566's delay).
- Open piece of the plan: the « does not take off » reading of the 32-tank fallback (index, hit, kill) is undecided;
  this reading gives its scale: 0 kills, hit < 0.002 at 40 k.
- Probe save_1/save_2 (`probe-checkpoint`, launch gate) for void shots and trigger vs alignment at sides 500–1000.

## Markers

- First non-zero `kill` window; `hit` > 0.01.
- `phi` keeps rising and `miss` keeps falling, or plateaus.
- `Hc` below −0.5 before any hit rise (σ narrowing on a policy that does not hit).
