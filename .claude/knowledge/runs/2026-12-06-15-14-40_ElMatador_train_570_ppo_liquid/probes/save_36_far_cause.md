# Run 570, save_36 / save_56 — why no far aim and no far fire: candidate causal chain (side 500)

| field | value |
|---|---|
| saves | save_36 (≈ 985 k; exports `save_36_side500_ep8_feat` + `save_36_side500`, 12 ep., 9 320 shots), save_56 (≈ 1513 k; `save_56_side500`, 4 ep., 3 049 shots) |
| rules | train rules, stochastic, 32 tanks; existing exports, no launch |
| scripts | `.claude/skills/rl-hypothesis/scripts/trigger_vs_hit.py`, `far_miss_decomposition.py` |
| question | the developer, 2026-12-08: « donc cherchons la cause alors » (after the nearest-enemy potential was not retained, [note](save_36_nearest_potential.md)) |

## 1. The trigger tracks the hit probability (cell = distance of the best-aligned target × its angle)

p_fire on armed decisions / hit per shell of the shots fired there, s36:

| target | < 0.5° | 0.5–1° | 1–2° | 2–5° | > 5° |
|---|---|---|---|---|---|
| 0–60 m | 0.84 / 0.77 | 0.76 / 0.73 | 0.76 / 0.71 | 0.62 / 0.68 | 0.15 / 0.44 |
| 60–100 m | 0.70 / 0.60 | 0.66 / 0.58 | 0.60 / 0.56 | 0.44 / 0.46 | 0.08 / 0.16 |
| 100–150 m | 0.45 / 0.34 | 0.39 / 0.36 | 0.38 / 0.36 | 0.22 / 0.27 | 0.05 / 0.08 |
| 150–250 m | 0.27 / 0.34 | 0.25 / 0.33 | 0.21 / 0.33 | 0.12 / 0.21 | 0.05 / 0.04 |

Rank correlation of p_fire with hit/shell over the 20 cells: 0.93 (s56, 17 cells with ≥ 40 shots: 0.89). The trigger is not blind to far targets: it fires as often as it hits.

## 2. Shell economy (2 shells per hit ⟹ break-even 0.5 hit/shell, structural)

Net shells per shot $= 2\,h - 1$ ($h$ hit/shell), all shots by distance of the best-aligned target, s36 (s56): 0–60 m +0.34 (+0.27), 60–100 m −0.03 (−0.05), 100–150 m −0.43 (−0.40), 150–250 m −0.63 (−0.55). Even aligned < 0.5° a shot beyond 100 m returns 0.68 shell for 1 spent.

## 3. The gun does not settle on an aligned target

Armed decisions aligned < 2° on the best target, s36 (s56):

| target | gun yaw motion per decision (median) | gun elevation motion | sd of tanh(μ) yaw / elevation | sd of the exploration noise yaw / elevation |
|---|---|---|---|---|
| 0–60 m | 1.59° (0.95°) | 1.02° (0.57°) | 0.41 / 0.42 | 0.05 / 0.07 |
| 60–100 m | 1.35° (0.92°) | 0.87° (0.64°) | 0.40 / 0.46 | 0.06 / 0.08 |
| 100–150 m | 1.50° (1.38°) | 0.89° (0.81°) | 0.38 / 0.49 | 0.10 / 0.10 |
| 150–250 m | 2.09° (1.64°) | 1.04° (0.92°) | 0.34 / 0.47 | 0.15 / 0.15 |

Full scale of the command: turret π rad/s = 18° per decision (0.1 s), gun 0.4 × = 7.2° per decision. The motion comes from the policy mean (sd 0.34–0.49 of full scale while aligned), not from the sampling noise (0.05–0.15). Over fire decisions on the nearest (|yaw| < 1°): median relative motion 1.15–1.38° yaw, ≈ 1° elevation at every distance; both < 0.3° on 5 / 410, 17 / 613, 5 / 148 shots. Elevation error at fire IQR 1.7–1.9° at every distance.

## 4. Instrument that failed

`far_miss_decomposition.py`: elevation error at the fire decision (`fire_pitch` + ballistic drop) does **not** predict the hit (100–150 m: 0.30–0.58 in every bin from −9° to +9°; 0.36 inside |yaw| < 1°, |e| < 0.5°), nor does the relative lateral speed. Not validated on a known case ⟹ the bias / spread split of the elevation error is undecided. Consistent with the gun moving ≈ 1° during the fire decision (the error at the decision is stale), not proven.

## Candidate chain (each link an indicator under train rules; link a → b not yet validated)

a. aligned, the gun keeps moving 1–2° per decision (policy mean) at every distance;
b. a constant angular error against a target whose angular size falls as 1/d ⟹ hit/shell of an aligned shot 0.77 → 0.60 → 0.34 → 0.34;
c. the trigger tracks the hit probability (0.93);
d. beyond ≈ 100 m a shot loses shells (2h − 1 < 0);
e. no far shots ⟹ the events give no credit for turning to a far enemy (credit ≤ 0 at 100–150 m, [note](save_36_nearest_potential.md)), and the potential weighs 1.5 %.

Prior knowledge agreeing: oracle of 2026-11-12 (older code, tolerance 1°): hit/shell of an aligned shot 0.36–0.42 at 100–200 m, 0.09–0.15 beyond 200 m — the agent at 100–150 m (0.34–0.36) is at the level of a 1°-tolerance oracle.

Discriminating evaluator for a → b (launch ⟹ G7): oracle probe on the current code with tolerance 0.3° vs 1°. If precision is the cause: hit/shell at 100–150 m ≥ 0.7 at 0.3° and ≈ 0.35–0.45 at 1°. If not (target motion, flight time, hit box): both ≈ 0.35–0.45.
