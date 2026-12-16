# Three whole dense rewards replayed on 570 (2026-12-16)

Removal test T1 of plan `2026-12-16_dense-reward`, asked by the developer (« y aurait-il un moyen de
les départager avec une mesure fiable ? »). Candidates of agent `idea-scout`, as stated in
`../../../comparisons/2026-12-16_game-symptoms-common-cause.md` (last section). Instrument
`.claude/skills/rl-hypothesis/scripts/dense_candidates_replay.py` (28 s, no launch), sampled probe
exports with the reward split and the centre file, side 500, saves 9 / 19 / 36 / 56 (24 / 24 / 12 / 24
episodes), save_36 side 1000 (4 episodes). Scope: recorded policies, not retrained; poses one frame
late; decor shapes not modelled in the line of sight; R = 2.4 m, effective range 60 m, speed and
rates the p99 of each export.

**None of the three passes at its limit. Fire 20° or more off the nearest is charged by all three;
neither the turn toward an off-field enemy nor the fine lay is credited at any save.**

Aim level: $\ell = \ln(\pi / \max(e, \theta)) / \ln(\pi / \theta)$, $e$ the gun axis off the firing
solution with the lead, $\theta = \arctan(R / \text{range})$. Rewards: 1 « ennemi tenu sous le
canon » $[n > 0] \max_j v_j \ell_j$ (+ hit pay and kill); 4 « secondes jusqu'au coup au but »
$\gamma\Phi' - \Phi$, $\Phi = [n > 0]\,\gamma^{T / 0.1\,s}$ (+ the run's reward); 5 « qui tient qui »
$\sum_j v_j([n > 0]\ell_j - [n_j > 0]\ell'_j)$ (+ hit pay, damage received × 3, death).

## Known answers

- The run's reward on `save_36_side500_ep16_allframes`, recorded cells: aligned shot under 100 m
  +2.8 se, shot 20° or more off +0.5 se — met (the recorded values, n 8 110 / 65 574). This script's
  fire cells keep ready decisions only: +3.3 / +1.0 there.
- Rebuilt gun elevation equals the exported one (p95 gap 0.000°); rebuilt bearing of the nearest
  within 0.50–0.99° of the exported yaw (median) — met. Range of the nearest: median gap 1.11–1.37 m
  against the 1 m announced — not met by the letter; the rebuilt range is horizontal between gun
  positions, the exported one runs to the chassis origin in 3D; the read was carried on.
- The level of the nearest enemy responds to the gun's noise toward it one decision later: +10.1 /
  +8.9 / +7.7 se in the turn cells 0–60 / 60–100 / 100–150 m, +0.5 / +2.9 / +4.5 in the lay cells
  (save_36); it falls 0.93 / 0.85 / 0.58 / 0.24 / 0.08 with the nearest at 0–2 / 2–5 / 5–30 / 30–90
  / 90–180° (< 100 m).

## At the limit (the dense term alone), save_36, all / even / odd episodes, se

| cell, armed | n | run's reward | 1 held | 4 seconds | 5 who |
|---|---|---|---|---|---|
| turn 0–60 m (held) | 4 818 | −0.4 / −0.2 / −0.4 | +0.9 / +0.8 / +0.6 | −0.8 / −1.3 / +0.1 | +1.7 / +1.5 / +0.9 |
| turn 60–100 m (held) | 18 359 | +2.5 / +1.7 / +1.9 | +0.6 / +0.2 / +0.5 | +1.1 / −0.2 / +1.5 | +1.9 / +1.8 / +1.0 |
| fine lay 0–60 m | 3 374 | −1.1 / −0.5 / −1.1 | −0.8 / −0.3 / −0.8 | −1.3 / −0.8 / −1.0 | +0.2 / +0.9 / −0.4 |
| fine lay 60–100 m | 7 115 | −0.3 / −0.3 / −0.1 | +0.1 / +0.2 / −0.1 | +0.1 / +0.8 / −0.7 | −0.6 / −0.5 / −0.3 |
| fine lay 100–150 m | 2 099 | +0.9 / +2.0 / −0.4 | +2.1 / +1.1 / +2.1 | +0.6 / −0.3 / +1.2 | +1.5 / +0.8 / +1.5 |
| fire aligned < 100 m | 3 962 | +3.8 / +3.3 / +1.9 | +0.2 / +1.0 / −0.8 | +0.6 / +1.5 / −0.8 | +0.5 / +1.5 / −0.6 |
| fire aligned 100–150 m | 973 | +0.5 / +0.7 / −0.1 | −2.6 / −0.8 / −2.8 | −2.2 / −0.3 / −2.6 | −1.6 / −0.5 / −1.8 |
| fire 20° or more off | 36 573 | −0.6 / −0.4 / −0.4 | −3.8 / −3.4 / −1.9 | −7.5 / −6.1 / −4.5 | −3.5 / −2.9 / −2.2 |
| fire at a decor shape | 461 | −0.5 / −1.5 / +1.4 | −2.5 / −2.8 / −0.9 | −2.9 / −2.8 / −1.4 | −0.7 / +0.6 / −1.8 |
| fire at an empty centre | 2 818 | −1.2 / −0.7 / −1.0 | −0.4 / −0.0 / −0.9 | −1.5 / −0.8 / −1.6 | −0.2 / +1.6 / −1.6 |

Cells passed by the rule (save_36, and save_9 or save_19): fire 20° off, all three; fire at a decor
shape at save_36 alone for 1 and 4; fire at an empty centre at save_9 or 19 alone. Far bands
unreadable at side 500 (fire aligned 150–250 m: 0 / 148 / 49 decisions at saves 9 / 19 / 36). Every
column, all saves and the weights 0.003 / 0.03 / 0.3 beside the events: `dense_candidates_replay.py`
output.

## Why the first one fails: the best enemy in sight

At side 500 the maximum over the enemies in sight stays at 0.53–0.60 with the gun 30–180° off the
nearest (0.94 within 2°): another enemy in sight lies near the gun's axis, as the maximum of run 562
saturated. Disposable reading, not a remedy: the same income on the nearest enemy alone, at the
limit.

| cell | save_9 | save_19 | save_36 |
|---|---|---|---|
| turn 0–60 m | +2.2 / +1.5 / +1.6 | +2.5 / +0.4 / +3.2 | +2.0 / +0.8 / +2.1 |
| turn 60–100 m | +4.5 / +2.8 / +3.6 | +6.9 / +4.1 / +5.7 | +3.0 / +2.8 / +1.7 |
| fine lay 0–60 m | +1.7 / +1.4 / +1.1 | −2.4 / −1.7 / −1.7 | −0.0 / +0.7 / −0.9 |
| fine lay 60–100 m | +0.1 / −0.5 / +0.6 | +0.1 / +0.3 / −0.2 | −0.7 / −0.8 / −0.1 |
| fire aligned < 100 m | −1.6 / −1.2 / −1.1 | −2.7 / −1.8 / −2.0 | −0.1 / +0.7 / −0.8 |
| fire 20° or more off | −5.4 / −3.7 / −3.9 | −2.9 / −2.9 / −1.2 | −2.8 / −2.7 / −1.1 |

On the nearest the turn is credited at every save; the fine lay is not, and the aligned shot is
charged at save_19 (the income stops with the enemy it kills or with the last shell).

## Reading

- What remains at the limit of every candidate: the fine lay (no cell beyond 2 se replicated), as
  under every dense form read since 571 save_48.
- The turn: lost to the maximum over the enemies in sight (1), to the turret's speed (4: a half turn
  costs about 1.5 s against a horizon of 50 s), to the enemies' lay on the tank (5).
- The trigger: all three charge the shot 20° off (−3.5 to −7.5 se at save_36), none keeps the
  aligned shot paid (+0.2 to +0.6 se against +3.8 under the run's reward).
