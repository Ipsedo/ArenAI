# Idle duel with images: where the side of the target is lost

2026-12-30, `idle_duel_014` (raw state vector) and `015` (scaled), one seed each, no training. 2048 duel starts, gun at rest and
born uniformly over the circle, 959 of them over 90° off; the same frames through save_0 and save_5 to save_10 of both runs, each
frame shown 1, 3, 10 and 60 times to the memory cell. The side (target left or right of the gun) is read as an AUC: 0.5 chance,
1 always right; ridge readers, 5 folds. The turret command is the agent's own, not a reader.

## Verdict

**Over 90° off, the side is readable at the memory's output (0.80 / 0.79) and the turret command, which is linear in that
output, does not follow it (0.52 / 0.54). By the rule written before the launch this is not a conclusion: one control failed
(the state alone gives 0.63, not 0.50) and the two runs fall in different rows. The gap holds with that leak removed.**

## Played duels, from the bench of the same day

save_9 and save_10, 256 duels per run, deterministic, born 30° or more off.

| | 014 | 015 | 011 / 012 / 013 (angle as numbers) |
|---|---|---|---|
| decisions over 18° off, per duel | 73 | 48 | 10 / 10 / 11 |
| command toward the target's side, 39.5–90° | 0.89 | 0.88 | 1.00 |
| same, 90–150° | 0.65 | 0.54 | 1.00 |
| same, 150–180° | 0.53 | 0.56 | 1.00 / 1.00 / 0.95 |
| killed in training, born over 90° off, last five tenths | 0.14, 0.27, 0.43, 0.56, 0.67 | 0.15, 0.38, 0.51, 0.62, 0.72 | 011: 0.90–0.93 |

Beyond 90° each run mostly turns one way (0.75–0.79 of the decisions for 014, 0.90–0.95 for 015). The shells lost far off
target come from the time spent there: 0.02–0.03 shell per decision over 18° off, 0.49–0.50 under 3°.

## Duel starts, target over 90° off, leak removed (± 0.02)

| | save_0 | save_5 | save_8 | save_9 | save_10 |
|---|---|---|---|---|---|
| 014 panorama encoder | 0.66 | 0.72 | 0.78 | 0.76 | 0.73 |
| 014 memory, 3 passes | 0.57 | 0.58 | 0.70 | 0.73 | 0.73 |
| 014 memory, 60 passes | 0.65 | 0.71 | 0.81 | 0.80 | 0.80 |
| 014 turret command, 60 passes | 0.58 | 0.31 | 0.45 | 0.47 | 0.52 |
| 015 panorama encoder | 0.66 | 0.73 | 0.79 | 0.80 | 0.81 |
| 015 memory, 3 passes | 0.58 | 0.60 | 0.65 | 0.64 | 0.63 |
| 015 memory, 60 passes | 0.66 | 0.75 | 0.76 | 0.77 | 0.79 |
| 015 turret command, 60 passes | 0.57 | 0.39 | 0.51 | 0.50 | 0.54 |

- The command moves from the wrong side toward chance: save_10 less save_5 is +0.21 (014) and +0.15 (015).
- The memory needs several passes to hold the side: 0.63 after 3 for 015, 0.79 after 60.
- At 18–39.5° the command is right at 0.92–0.94 (raw).

## Controls

- The hand-run layers give the actor's own decision, gap 0, on all 14 saves.
- The target is in the panorama: a network of the encoder's shape, taught the bearing on the same frames, reads the side at 0.96
  beyond 90° (held out), median error 5°. The agent's encoder is at 0.73–0.82.
- Shuffled sides: 0.53 / 0.48 beyond 90°, 0.38–0.59 by band.
- Failed: the state alone, 0.63 beyond 90°. The untrained panorama gives 0.67 and the camera, which does not see the target there,
  0.65. State and untrained camera together: 0.70. « Leak removed » compares duels of equal leak score, in 12 slices; that score
  itself then keeps 0.56. What in the scene betrays the side was not looked for.

## Limits

- One seed per run. A frozen frame shown 60 times is not a played duel: the turning gun changes the picture.
- Not separated: a command still being learned, or a learning signal too weak on the side to turn to. Turning the wrong way still
  reaches the target, later.

`ev=6178cac7 on=observation,network,loss,reward` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
