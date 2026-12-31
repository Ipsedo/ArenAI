# Idle duel with images: the turn to a target behind gets no credit while the panorama should learn it

2026-12-31, `idle_duel_016` (births drawn over the map), save_2, save_5, save_10 (20 k, 50 k, 100 k index), 960 duels each born over 90°
off, sampled play, no training. Rule written before the launch: `outputs/idle_duel_panorama_signal_2026-12-31/rule.md`, raw data beside it.

## Verdict

**Up to 50 k index, a turret move toward a target behind is worth nothing: neither to the learner (+0.008 ± 0.004) nor in what the duel pays
(+0.004 ± 0.006), against +0.037 to +0.063 for an agent that gets the angle and learns the turn. There is no signal for the panorama to learn
from, before any question of network. By the rule: next, how the turn is tried and paid (formulation gate).**

At save_10 the credit is there (+0.020 ± 0.007, just over the threshold): the path from it to the panorama's weights was not measured.

## Credit

Mean of (advantage in its own sd) × (turret noise of the decision in σ) × (side of the target), target 90–170° off. Told: the learner's
advantage (GAE 0.95). Paid: the same with λ = 1, the critic as a baseline only.

| | told | paid | decisions |
|---|---|---|---|
| 016 save_2 | 0.000 ± 0.007 | −0.004 ± 0.010 | 17 426 |
| 016 save_5 | +0.014 ± 0.006 | +0.011 ± 0.008 | 15 850 |
| **016 save_2 and save_5** | **+0.008 ± 0.004** | **+0.004 ± 0.006** | 33 276 |
| 016 save_10 | +0.020 ± 0.007 | +0.024 ± 0.013 | 17 081 |
| 012 save_1, angle as numbers | +0.037 ± 0.010 | +0.020 ± 0.013 | 3 856 |
| 012 save_2, angle as numbers | +0.063 ± 0.015 | +0.061 ± 0.025 | 4 388 |

| rule, in this order | read on save_2 and save_5 | |
|---|---|---|
| side dealt at random beyond 2.5 se: reader at fault | −0.001 ± 0.004 | no |
| told ≥ +0.018: the credit arrives, look at its path in the network | +0.008 | no |
| paid ≥ +0.018, told under: the critic loses it | +0.004 | no |
| both under: how the turn is tried and paid | upper bounds +0.017 and +0.016 | **yes** |

Target 45–90° off, same saves: told +0.068 ± 0.019. The credit stops behind, not outside the camera's view as a whole.

## What the duel looks like, born behind

| | 016 save_2 | 016 save_5 | 016 save_10 | 012 save_1 | 012 save_2 |
|---|---|---|---|---|---|
| gun ever within 18° of the target | 0.06 | 0.16 | 0.80 | 0.52 | 0.81 |
| duels that pay anything | 0.03 | 0.11 | 0.68 | 0.19 | 0.61 |
| shells fired while over 90° off | 8.5 | 7.6 | 3.3 | 4.9 | 3.4 |
| decisions in the duel | 25 | 27 | 51 | 33 | 46 |

Early on the reserve is emptied before the gun gets there. That is not what takes the credit away (Leads).

## Leads

- Reading outside the rule: the credit appears on the decisions of a turn already going the right way (save_5 +0.022 ± 0.009, save_10
  +0.030 ± 0.011), not on those of a turn going the wrong way (+0.001 ± 0.007, +0.004 ± 0.010); the gap is under 2 se on each save.
  About 40 % of the decisions behind are in a turn the wrong way.
- Emptied reserve as the cause of the missing credit: refuted, `2026-12-31_idle-duel-held-trigger.md`.

## Before the launch, free

`014` / `015` save_10, the 2304 duels of `2026-12-30_idle-duel-turn-pay.md`, agent as saved: 90–135° +0.001 ± 0.014 / +0.002 ± 0.018,
45–90° +0.046 ± 0.017 / +0.030 ± 0.020.

## Controls

- Known answer: 012, which learns the turn, gives +0.037 and +0.063. A credit of +0.040 added to the advantage raises the reading by 0.040.
- Noise read back from the played command: mean 0.00, sd 1.00.

## Limits

- One seed. The upper bounds pass under the threshold by 0.001–0.002: near the line.
- 012 is blind and on the single birth square: a scale for the credit, not a twin of 016.
- In the arena (571), the same credit was already near nothing out of view (archive, M46–M50), under another reward.

`ev=8d785e5e on=observation,network,loss,reward,spawn` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
