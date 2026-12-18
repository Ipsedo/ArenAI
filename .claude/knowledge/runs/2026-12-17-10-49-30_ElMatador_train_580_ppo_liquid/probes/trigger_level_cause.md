# Run 580 — why the trigger fires off target while the critic does not pay it

| | |
|---|---|
| question | 580 s7 fires off target at p 0.33–0.42 (570 s36: 0.05–0.14) while fire − hold off target is null to negative (`opening_shots.md`): why? |
| instruments | existing probe JSONs and exports of 570–580; game matches of the equal-index cohort (`match_metrics.py`, `opening_fire.py`); offline GAE γ 0.998, λ 0.95 from the probe critic (sequential, as the trainer's `evaluate_critic`); scratch scripts value-per-shell and cut-bonus ablation (not kept) |
| cost | free readings, no launch |

## 1. The premise was a training-stage artefact

Trigger p_fire ≥ 20° off target (stochastic probes, `metrics.trigger.p_fire_off_axis`):

| index | runs |
|---|---|
| 54 k | 570 0.53, 571 0.58, 574 0.52, 575 0.44, 578 0.56 |
| 81–135 k | 579 0.47–0.71, 571 0.54 |
| 162–216 k | 571 0.42–0.52, **580 s7 0.32 / 0.37** (sides 550 / 1000) |
| 243–297 k | 574 0.15–0.21, 575 0.16–0.18, 572 0.28, **580 s11 0.21 / 0.13** |
| 513–972 k | 570 0.05, 571 0.06 |

Every run starts flat at 0.5 and becomes selective over 0.2–0.6 M. 580 is on that path, not flattened: at s11 it is
within the 574 / 575 range. 570 has no probe between 108 k and 513 k.

## 2. What remains at equal index: a higher trigger level in game

Game matches, 8 per cell, alive dry at 10 s (sides 1000 / 500), ↓ better:

| 570 s9 (243 k) | 574 s9 / s11 | 575 s11 | 579 s7 (189 k) | 580 s7 (189 k) | 580 s11 (297 k) |
|---|---|---|---|---|---|
| 0.20 / 0.37 | 0.36 / 0.47, 0.28 / 0.22 | 0.37 / 0.40 | 0.30 / 0.47 | **0.56 / 0.63** | **0.53 / 0.58** |

`opening_fire.py`: 580 fires 2–3× faster than 570 s9 in every gun state (shells per armed second on target
2.3–4.3 vs 1.0 at side 1000, in the void 0.23–0.26 vs 0.08), with a similar on-target / void ratio (10–17 vs 13):
a higher level, not a lost selectivity. The deterministic probe at s7, one code variable apart (579 vs 580: the episode cut),
agrees: emptied by 10 s 0.61 vs 0.38 (side 1000, +6.0 se), p_fire ≥ 20° off 0.29 vs 0.23 (+3.1 se); side 550
first empty 4.2 vs 6.0 s (−3.8 se). One seed per run: seed spread is unknown (cohort range 0.20–0.37 at side 1000).

## 3. Credit paths measured — none pays the shot

| candidate chain | measurement | result |
|---|---|---|
| the critic pays the off-target shot | fire − hold, ≥ 5° off, 100 m +, first 10 s (`opening_shots.md`) | refuted: +0.6 to −3.0 se, as on 570 |
| the critic does not price a shell (cut removes the dry tail where a dry tank pays) | OLS of V on shells held, fixed effects time × range × angle, se by tank life | refuted: 580 s7 / s11 stochastic +0.018 to +0.028 per shell (2.8–6.9 se), as 570 (+0.005 to +0.019) and 579 (+0.008 to +0.034) |
| the reward paid at the cut reaches the dumping shots | reward on the cut row; GAE with and without it, fire − hold by time before the end | the cut pays every living tank +0.37 to +0.50 (a hit's size; ordinary step +0.002 to +0.009) — the aim potential closed to 0 at `truncated` (`train_environment.cpp`: `next = done ∥ truncated ? 0`), 0.2–3.3 s after the last shell on 580 s7, 13–20 s on 579 s5. Removed, fire − hold moves by ≤ 0.03, within noise, in every time band and on off-target decisions: refuted as a credit to the fire action |

## Verdict

- Established: the opening dump of 580 is a higher trigger level, in every gun state, than 570 / 574 / 575 / 579 at
  equal index; between 579 and 580 (episode cut only) +3.1 se on the probe, ≈ 1.5–2 sd in game, one seed each.
- Refuted: the three credit chains above. No measured credit makes firing pay more on 580.
- Undecided: whether the episode cut causes the level (no credit path found; seed spread unknown), or whether it is
  seed noise. The aim potential paid at the cut is a reward of a hit's size on every cut row; it does not reach the fire
  action in the probe's GAE.
