# Idle duel with images: what turning to the target's side pays

2026-12-30, `idle_duel_014` (raw state vector) and `015` (scaled), save_10 (100 k index), one seed each, no training. 2304 duels,
sampled play, guns born uniformly over 90–180° off, 384 duels per arm and per run, cap 100 decisions, seeds 7201 and 7202.
Raw data: `outputs/idle_duel_turn_pay_2026-12-30/`.

## Verdict

**Only the whole turn pays. Turned to the target's side all the way, at the agent's own speed, the gun arrives with 0.10 ± 0.01
more of the duel's pay; shifted a little toward that side, it gains nothing (−0.003 ± 0.014). By the rule written before the
launch: more index does not lead to the right turn; next, how the turn is tried and paid (formulation gate).**

## Reading

Pay left on arrival: 0.9 per shell fired before the gun is within 18°, times 0.99 per decision, 0 when it never gets there.
Differences with the agent as saved, adjusted on birth side and angle, bootstrap over duels.

| | pooled | 014 | 015 |
|---|---|---|---|
| shifted by 0.3 toward the side, over 90° | −0.003 ± 0.014 | +0.009 ± 0.022 | −0.015 ± 0.018 |
| whole turn to the side, own speed | +0.100 ± 0.012 | +0.132 ± 0.017 | +0.067 ± 0.015 |
| same, on the discounted reward of the whole duel | +0.28 ± 0.10 | +0.52 ± 0.15 | +0.04 ± 0.13 |
| gun never on target: agent / shifted / whole turn | | 0.135 / 0.125 / 0.010 | 0.104 / 0.122 / 0.021 |

0.3 is what 100 k index more would bring at the pace of save_5 to save_10 (below).

| rule, in this order | next | |
|---|---|---|
| whole turn under 2 standard errors | what the duel pays | no |
| shift at +0.036 or more | 200 k from zero | no |
| shift under +0.036 | how the turn is tried and paid | **yes** |

## What the saves learned beyond 90°

Turret command on the 2048 duel starts of `2026-12-30_idle-duel-target-side.md`, 60 passes, before tanh: half the gap between
targets on either side (side), and what is common to both (one-way turn).

| | save_5 | save_8 | save_9 | save_10 |
|---|---|---|---|---|
| 014 side / one-way | −0.15 / +0.04 | −0.03 / −0.20 | −0.02 / −0.26 | +0.02 / −0.54 |
| 015 side / one-way | −0.08 / +0.13 | +0.03 / +0.43 | +0.01 / +0.44 | +0.04 / +0.38 |

The rise of the kills born over 90° off comes with a turn made always the same way, not with the side: a lead, the two are not separated.

## Leads

- Split seen after the reading, not in the rule: the shift gains when the target is on the side the agent already turns to
  (0.735 against 0.706) and loses on the other (0.545 against 0.578), ± 0.02 each. It fits a step that slows the usual turn
  before the opposite one is worth it; the difference is 2.2 standard errors.
- Same pay, angle as numbers: `011`–`013` turn to the right side at 1.00 over 90–150°. The pay alone does not forbid it.

## Controls

- Agent arm: command equal to the network's own, gap 0.0. Arm labels shuffled: 0.000 (sd 0.013).
- One duel counted by hand: 33 decisions, 1 shell, 0.646.
- The bench of the day gave the same sign: right against wrong first turn 0.73 / 0.56 (014), 0.80 / 0.59 (015), direction not imposed.

## Limits

- The rest of the agent is held as saved. More index may still raise the kills by a stronger one-way turn.
- For 015 the gain of the whole turn is on arrival; it is not seen on the reward of the whole duel.
- The true side is given to the shifted arms: a diagnostic, not a remedy.
- Dropped form: the learner's update replayed on fresh play. Its noise on the side of the command is about 0.005 per update
  (4 updates with shuffled advantages, 90 steps) against about 0.001 to read.

`ev=6178cac7 on=observation,network,loss,reward` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
