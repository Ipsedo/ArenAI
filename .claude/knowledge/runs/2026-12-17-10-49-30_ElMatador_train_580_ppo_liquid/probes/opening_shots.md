# Run 580 against 570 save_36 — the opening shots (M1)

| | |
|---|---|
| question | is the opening salvo fired off target or out of range, and does the critic pay it? |
| exports | existing probes, 4 episodes each: 580 s7 stochastic sides 550 / 1000; 580 s12 deterministic sides 550 / 1000 (no stochastic export); 570 s36 stochastic side 500 and side 1000 with 4 shapes (`shapes4`, no plain side-1000 export with rewards) |
| window | steps 0–100 (first 10 s), armed decisions (`can_fire`, reserve > 0) |
| credit | GAE γ 0.998, λ 0.95 from the probe's critic values and rewards (sequential, as the trainer's `evaluate_critic`); fire − hold of the fire action per angle × range cell, se clustered by tank life: `rl-hypothesis/scripts/fire_bias_gradient.py <prefix> --steps 0 100` |
| shells | per landed shell (`_shots.csv`), fire step ≤ 100: angle and range to the best target, hit |

## Where the opening shells go

| export | shells / tank in 10 s | share ≥ 5° off | share < 5°, < 100 m | median range | hit / shell |
|---|---|---|---|---|---|
| 570 s36, side 500 | 16.0 | **0.14** | **0.54** | **88 m** | **0.434** |
| 580 s7, side 550 | 14.0 | 0.43 | 0.30 | 140 m | 0.211 |
| 580 s12 det, side 550 | 15.7 | 0.17 | 0.50 | 93 m | 0.375 |
| 570 s36 shapes4, side 1000 | 8.2 | **0.44** | 0.05 | **242 m** | **0.117** |
| 580 s7, side 1000 | 9.0 | 0.70 | 0.00 | 336 m | 0.010 |
| 580 s12 det, side 1000 | 5.7 | 0.48 | 0.00 | 291 m | 0.062 |

At s7 the opening salvo is fired off target: 0.43 / 0.70 of shells ≥ 5° off (570: 0.14 / 0.44), and at side 1000
out of range (median 336 m, hit / shell 0.010). At s12 (deterministic) side 550 is back near 570; side 1000 stays
worse (0.48 off, 0.062).

## Trigger level by cell (mean p_fire, armed, first 10 s)

| export | < 5°, 40–100 m | < 5°, 100–400 m | 5–20° | ≥ 20° |
|---|---|---|---|---|
| 570 s36, side 500 | 0.58 | 0.24–0.30 | 0.06–0.14 | 0.05–0.08 |
| 570 s36 shapes4, side 1000 | 0.40 | 0.10–0.26 | 0.06–0.08 | 0.06–0.08 |
| 580 s7, side 550 | 0.79 | 0.49–0.57 | 0.35–0.42 | 0.33–0.40 |
| 580 s7, side 1000 | — | 0.37–0.50 | 0.38 | 0.39–0.40 |
| 580 s12 det, side 550 | 0.85 | 0.42–0.50 | 0.20–0.36 | 0.12–0.19 |
| 580 s12 det, side 1000 | — | 0.19–0.36 | 0.14–0.17 | 0.15–0.17 |

At s7 the trigger is flat against the angle at side 1000 (0.37–0.40 off target vs aligned) and above 570's off-target
level at both sides (3–7×). At s12 the selectivity is partly back; off target stays 2–3× 570's.

## Does the critic pay the off-target opening shot?

Fire − hold advantage in value units (se clustered by tank life), first 10 s:

| export | aligned < 5°, 40–100 m | aligned 100–400 m | 5–20° (100 m +) | ≥ 20° (100 m +) | net push on the fire logit |
|---|---|---|---|---|---|
| 570 s36, side 500 | +0.67 (+4.6 se) | +0.41 / +0.44 (+2.6 / +3.0) | +0.08 / +0.05 (+0.6 / +0.3) | −0.25 / −0.02 (−1.4 / −0.2) | +0.011 |
| 570 s36 shapes4, side 1000 | — | +0.30 / +0.00 (+1.8 / +0.1) | −0.09 / −0.09 / −0.12 (−1.7 / −2.8 / −2.0) | −0.05 / −0.02 / −0.03 (−1.2 / −0.9 / −1.1) | −0.100 |
| 580 s7, side 550 | +0.82 (+4.3) | +0.10 / +0.19 (+0.7 / +1.5) | −0.07 / −0.07 (−0.7 / −0.7) | −0.11 / −0.13 (−1.4 / −1.5) | +0.015 |
| 580 s7, side 1000 | — | +0.16 / −0.01 (+1.3 / −0.2) | −0.02 / −0.06 / −0.10 (−0.5 / −1.5 / −2.6) | −0.03 / −0.04 / −0.07 (−0.7 / −0.6 / −1.1) | −0.010 |
| 580 s12 det, side 1000 | — | +0.29 / +0.00 (+2.5 / +0.0) | −0.02 / −0.09 / −0.21 (−0.6 / −1.8 / −3.0) | −0.06 / −0.07 / −0.17 (−1.7 / −1.7 / −2.5) | +0.021 |

Over all armed opening decisions, fire − hold: 570 s36 side 500 +6.5 se; 580 s7 +2.9 se (550), −2.0 se (1000).

- The comparison with 570 s36 (972 k) against 580 s7 (189 k) is not at equal index: see `trigger_level_cause.md`.
- **Refuted: the critic does not pay the off-target opening shot.** In every export, firing ≥ 5° off beyond 100 m
  is credited within noise of holding or below it (+0.6 to −3.0 se), as on 570. The off-target opening shot is mildly charged, never paid.
- The net push of the opening on the fire logit is within ±0.02 of the total |push| at s7: the opening's own
  credit neither builds nor removes the flat trigger.
- The difference with 570 is the trigger, not the credit: at equal (null-to-negative) credit off target, 580 s7
  fires there at 0.33–0.42 against 570's 0.05–0.14.

## Limits

- 4 episodes per export; 580 s7 side 1000 episodes last 7.5 s (median), the episode cut ends them all dry: the
  opening is the whole episode.
- Side 550 (580) against 500 (570); 570 at side 1000 only with 4 shapes in the square; 580 s12 only deterministic.
