# Idle duel with images on drawn sites: the panorama does not learn the tank

2026-12-31, `idle_duel_016` (100 k index, 21 450 s): `idle_duel_014` with the birth square drawn over ± 700 m, the one difference; same
seed, one run each. Rule written before the run (`257ee7ab`), applied as written. Raw data: `outputs/idle_duel_bench_2026-12-31/`.

## Verdict

**Taking the false cue away does not teach the turn. The agent aims (0.71 hit per shell), but a target behind it gets a turn to the right side
one time in two (0.49 ± 0.03), and the tank alone in the panorama pushes the turret by +0.01, flat since save_5. By the rule: the panorama
does not learn the tank, even without the relief; next, the learning signal the panorama gets (formulation gate).**

## The rule

| in this order | read | |
|---|---|---|
| under 0.40 hit per shell at save_10: did not learn to aim | 0.71 ± 0.03 | no |
| right side ≥ 0.80: it reads the tank | 0.49 ± 0.03 | no |
| right side ≤ 0.60, tank alone ≥ +0.10: sees the tank on its flank, not the turn behind | +0.01 | no |
| right side ≤ 0.60, tank alone < +0.10: the panorama does not learn the tank | 0.49, +0.01 | **yes** |
| within it, push up by ≥ 0.05 from save_5 to save_10: go on to 200 k | +0.00 to +0.01 | no |

## Played duels

Deterministic, born 30° or more off, drawn sites for both runs, 128 duels per save.

| | 014 save_9 | 014 save_10 | 016 save_9 | 016 save_10 |
|---|---|---|---|---|
| hit per shell | 0.69 ± 0.04 | 0.80 ± 0.03 | 0.67 ± 0.04 | 0.71 ± 0.03 |
| killed | 0.62 | 0.73 | 0.66 | 0.75 |
| right side, born 90–170° off | 0.59 | 0.52 | 0.43 | 0.55 |
| — target on one side / on the other | 0.18 / 1.00 | 0.08 / 0.96 | 0.13 / 0.73 | 0.10 / 1.00 |
| right side, born 30–90° off | 0.62 | 0.65 | 0.82 | 0.76 |
| decisions over 18° off, per duel | 80 | 62 | 53 | 30 |

Two saves together, right side: 014 0.55 ± 0.02 (122 duels), 016 0.49 ± 0.03 (121). Both still turn one way whatever the side. In training,
016 kills 0.65 of the targets born behind over the last tenth (014: 0.67): the one-way turn reaches them.

## What the panorama does to the turret

Command before tanh, 512 starts on drawn sites (sky contrast +0.2 ± 0.3). Push toward the target, mean of 45° and 68°.

| | 014 save_10 | 016 save_5 | 016 save_9 | 016 save_10 |
|---|---|---|---|---|
| whole | +0.04 | 0.00 | +0.01 | +0.01 |
| tank alone | +0.05 | 0.00 | 0.00 | +0.01 |
| tank wiped | −0.01 | 0.00 | 0.00 | 0.00 |
| command moved by another duel's panorama | 0.31 | 0.03 | 0.05 | 0.05 |
| command moved by another duel's camera | 0.46 | 0.35 | 0.52 | 0.59 |

Outside the rule, read after it: without the relief to read, the turret almost stops listening to the panorama; it steers by the camera.

## Controls

- Right-side reader: 011 (angle as numbers) 0.99, sides shuffled 0.50, on the bench of 2026-12-30.
- 014 on newly drawn starts: tank alone +0.05, as on the starts of `2026-12-30_idle-duel-scenery.md`.
- Hand-run layers against the actor's own decision: gap 0.

## Limits

- One seed. 200 k was not tried; the rule stops it on the flat push.
- Why the panorama does not learn the tank is not established: the signal it gets was not measured.
- 014 was not trained on drawn sites: its hits here are not a comparison of what each learned to aim at.

`ev=8d785e5e on=observation,network,loss,reward,spawn` — disposable scripts, not in the repo.
