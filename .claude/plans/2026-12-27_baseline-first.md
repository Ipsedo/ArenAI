# Plan — a baseline first, then the game, one rung at a time

## Goal

A policy trained from zero by RL alone, on the player's inputs and actions, that aims, hits from far, saves its
shells and turns to the enemy on its flank, judged by the developer playing it. It is reached by a ladder of tasks:
no rung is climbed, and no piece added, before the rung below is passed.

## Decided

The developer's message of 2026-12-27.

- Kept: the inputs (an image drawn with Vulkan, at least the view like the player's camera; one vector of
  proprioception and tank state) and the actions (drive, turret and canon, fire, zoom). Same meaning, origin, form.
- RL only, no supervision.
- A rung passes at hit per shell and killed ≥ 0.80 on two consecutive saves, for every seed trained (training gate, step 2).
- The rung of step 2 also asks that the turret turn to the side the target is on: a sweep always the same way does not pass it.
- Everything else is in question: panorama, reward, memory cell, network, spawn, reserve handling in training,
  opponents, episode end, hyperparameters. A past « validated » is not an argument for a piece.

## What is known

| fact | figure | source |
|---|---|---|
| The learner fails the simplest task: motionless target, 30–60 m, that never fires | 0.54 ± 0.02 hit per shell at 100 k index, a scripted shooter 0.97; still rising from 40 k to 90 k; one seed | `.claude/knowledge/comparisons/2026-12-26_idle-duel.md` |
| Perfect sight does not lift it under the game's reward and births mostly on target | angle given as numbers: 0.44 / 0.48 / 0.48 hit per shell at 100 k index, 3 seeds; the trigger fires at every cooldown whatever the angle | same note |
| Perfect sight passes at 100 k under the duel's current rules | hit paid 0.9 per shell fired before it, discount 0.99, guns born uniformly over the circle (`idle_duel_011`–`013`): 0.93 / 0.86 / 0.86 hit per shell at save_10, 0.92 / 0.90 / 0.88 at save_9; the births moved it, from 0.59–0.62 | `.claude/knowledge/comparisons/2026-12-30_idle-duel-scaled-state.md`, `2026-12-28_trigger-cause-retested.md` |
| Waiting pays, sparing shells does not | save_10 of 002–004, born 30° or more off: no shot over 18° off, killed 0.65 → 0.92; perfect aim with the learned trigger, killed 0.92 at 0.64 hit per shell | same note |
| What that training saw | 1.59 M live decisions, half of the 3.2 M stored; 42 816 duels; 9.5 h | `outputs/idle_duel_001_ppo_liquid/duels.csv` |
| The state vector enters unscaled | the six wheels carry 0.75 of its variance, the shells left 0.00008, the cooldown 0.00004; shells swapped between tanks move the encoder's output by 0.02 of its spread, wheel spin by 1.08 | run 591 save_19 (513 k), side 500, 1 episode, 10 119 live rows |
| Trainings are slow | 6–10 decisions per second of wall clock (570, 580, 588, 591), against about 40 when a checkpoint only plays | save times; machine memory |
| Trainings are small | 64 M tank-decisions at most under recent rules (570, 571), dead tanks included, 134 M ever (429); published arena combat from pixels: 384 M and more | `comparisons/2026-12-26_ideas-whole-solution.md`, agent `archivist` |
| Verdicts rest on one seed | no configuration was repeated on purpose; two near-twins reached the same arena side 84 k index apart (564, 565) | agent `archivist` |
| Never varied | opponents other than the learning policy itself (frozen, scripted, past); memory cell against none, all else equal | agent `archivist` |
| Sight alone may not be enough | small network given a noisy angle, event reward, 5 seeds: 0.44 hit per shell and within 1° for 0.10 of the time; a denser reward doubles that time. Its undertraining was not ruled out | `comparisons/2026-12-14_turret_bench_rewards.md` |
| With images, 100 k is not enough, scaled vector or not | hit per shell / killed at save_10: 0.70 / 0.65 raw (`idle_duel_014`), 0.71 / 0.77 scaled (`015`); 0.86–0.93 / 0.90–0.95 with the angle as numbers; one seed each, the scaling's effect within noise | `.claude/knowledge/comparisons/2026-12-30_idle-duel-scaled-state.md` |
| With images, the turret does not turn to a target behind it | target over 90° off: a side is readable at the memory's output (0.80 / 0.79, chance 0.5; the relief's, two rows below), the turret command is at 0.52 / 0.54, up from 0.31 / 0.39 at save_5; one control failed, no conclusion by its rule | `.claude/knowledge/comparisons/2026-12-30_idle-duel-target-side.md` |
| Turning to the target behind pays only as a whole | save_10, 2304 duels: whole turn +0.100 ± 0.012 of the pay left on arrival, a shift of 0.3 toward the side −0.003 ± 0.014 | `.claude/knowledge/comparisons/2026-12-30_idle-duel-turn-pay.md` |
| With images, the panorama turns the turret by the relief, not by the tank | tank wiped out: same push (+0.42 → +0.40 at 45°, −0.28 → −0.29 at 135°, `014` save_5); tank alone: +0.06 | `.claude/knowledge/comparisons/2026-12-30_idle-duel-scenery.md` |
| The single 60 m birth square makes that false cue: open sky toward the target and half a turn away, hence the wrong turn behind | births moved over the map: push +0.31 → +0.04, contrast of the relief +8.3 → +0.2 | same note |
| Without that false cue, the panorama does not learn the tank | `idle_duel_016`, births drawn over ± 700 m, one seed, 100 k: right side 0.49 ± 0.03 behind, tank alone +0.01, flat from save_5; hit per shell 0.71 | `.claude/knowledge/comparisons/2026-12-31_idle-duel-drawn-sites.md` |
| Up to 50 k, a turret move toward a target behind gets almost no credit | `idle_duel_016` save_2 and save_5: told +0.009 ± 0.004, against +0.034 / +0.065 for `012`; paid +0.010 ± 0.007, undecided; gun ever on target in 0.06 / 0.16 of the duels, reserve emptied first | `.claude/knowledge/comparisons/2026-12-31_idle-duel-panorama-signal.md` |
| The emptied reserve is not what takes that credit away | trigger held until the gun arrives, `idle_duel_016` save_2 and save_5: signal +3.5 ± 2.0, paid +2.1 ± 2.0, `012` at +29 to +38 | `.claude/knowledge/comparisons/2026-12-31_idle-duel-held-trigger.md` |
| A noise that swings the gun further brings that credit | same saves, no training: one draw held 1 s, signal +32.5, paid +27.3 ± 3.3 in the duel as trained; a noise 3 times wider without duration, weaker: +22.5, paid +12.6 ± 3.2; the lasting form a training can score: +23.1, paid +17.8 ± 3.3 on left-right and elevation, +28.1, paid +21.5 ± 3.3 on left-right alone; the lasting elevation costs the duel (reward 0.094 against 0.155) | `.claude/knowledge/comparisons/2026-12-31_idle-duel-held-noise.md` |

Not established: whether the credit seen at save_10 reaches the panorama; what makes the image agent turn one way; whether the camera, too, reads the relief; the 0.80 bar of the angle agents
on drawn sites.

## Open

| piece | step | gate |
|---|---|---|
| the number of seeds of the later rungs (proposed: 3) | 3 | training |
| the reward of the baseline (proposed: hit, kill, death, nothing else) | 3 | formulation |
| the panorama: added only if a target outside the camera's view is not found without it | 4 | formulation |
| the memory cell: kept only if it beats the memoryless network on a rung | 3 | formulation |
| the threshold of the right side of the turn, target born 90–170° off (the readings so far took ≥ 0.80) | 2 | training |
| the plan `2026-12-25_one-solution-per-game-problem.md`: deleted, or kept beside this one | now | — |

## Steps left

### → 2. A panorama that learns the tank

On births drawn over the map the turret steers by the camera and hardly listens to the panorama: a target behind gets a turn to the right side one time in two
(`.claude/knowledge/comparisons/2026-12-31_idle-duel-drawn-sites.md`).

- The panorama has almost nothing to learn from early on: hardly any credit for turning toward a target behind up to 50 k index
  (`.claude/knowledge/comparisons/2026-12-31_idle-duel-panorama-signal.md`).
- It stays absent with the shells kept until the gun arrives (`2026-12-31_idle-duel-held-trigger.md`, same folder).
- It appears when the turret noise swings the gun further, by lasting 1 s or by being 3 times wider (`2026-12-31_idle-duel-held-noise.md`, same
  folder). The form for the training is the developer's, `docs/decisions.md` row 2026-12-31; left-right alone, it brings
  the credit without training; on the elevation too, it costs the duel (same note).
  The wider noise comes second.
- Trained from zero (`idle_duel_017`), the lasting left-right noise keeps the agent from learning to aim: 0.16 hit per shell against 0.71, its
  shells gone before the gun arrives (`2026-12-31_idle-duel-lasting-noise-training.md`, same folder). Nothing is said on the turn.
  The early stop is not the cause: without it (`idle_duel_018`), 0.14 at 50 k index against 0.28 for `016`, same note. This noise is dropped.
- At 100 k index the side of the turn is not what holds `016` under the bar: a gun arrived by the long way kills as much (0.89 against 0.81);
  the lost duels are those where the reserve is emptied with the gun never within 18° of the target (17 of 128) and those cut at 300 decisions
  (6 of 128); without the first kind, killed 0.865 and 0.80 hit per shell. In training that kind was still falling at the stop
  (`.claude/knowledge/comparisons/2027-01-01_rival-causes-image-duel.md`, with the 13 leads standing).
- Training `idle_duel_019`, launched by the developer: `idle_duel_016` with `--nb_steps 200000`, the one difference; seed 1, about 12 h
  (`016`: 5 h 58 for 100 k). Resuming is not supported: it starts from zero, and the sites are drawn unseeded, so its first 100 k are a second
  draw of `016`, not a copy. Its binary is `017`'s: the trainer of `9770bb8d` at persistence 0, read as scoring like `016`'s, never run.
- Read from save_10 on: 128 duels, deterministic, drawn sites (`--shooter saved`, seeds 9101–9104, `--min_offset_deg 30`), hit per shell,
  killed, and the duels by how they end. The run may be stopped at the first line met.

| in this order | says | next |
|---|---|---|
| at save_10, hit per shell over 0.15 away from `016`'s 0.71 | two draws of one configuration differ that much: every one-seed reading with images is weakened | to the developer with both curves, before any other line |
| hit per shell and killed ≥ 0.80 on two consecutive saves | `016` was cut while climbing; the hits no longer hold the rung | the right side of the turn read on those saves: at its threshold (Open) the rung passes, seeds 2 and 3; under it, leads 4, 5 and 6 of the note |
| under 0.80 at save_19 and save_20, 10 or more duels of 128 emptied with the gun never within 18° on both | a floor: the reserve emptied from birth | the probe of lead 2: the site against the memory cell's birth draw |
| under 0.80 at save_19 and save_20, fewer than 10 such duels | something else holds it | the recount by kind, then lead 3 |

- Still untested (`2026-12-30_ideas-turn-to-target-behind.md`, same folder): births that open outward
  from the gun axis, which would teach the false cue first on the single square.

### 3. The bare baseline

On the same duel, remove what the task does not need, one piece at a time, each removal kept when the rung still
passes: panorama (target born in the camera's view), memory cell, aim potential, separate critic encoders. What is
left is the baseline, archived with its 3 seeds and their spread: the noise floor of every later comparison.
Its time is profiled here (play, actor update, critic update), and the largest part cut.

### 4. The ladder

Each rung starts from the baseline; a piece comes in only when a rung fails without it.

| rung | new difficulty | game problem it settles |
|---|---|---|
| a | target anywhere around the tank | no turn to the flank, endless sweep |
| b | target at 60–300 m | no hit from far |
| c | target that drives | aim on a mover |
| d | target that fires back, a frozen earlier save | survival |
| e | several tanks, frozen earlier saves | choice of target, reserve emptied |
| f | the game's 16 tanks and sides | all, in a match, then the developer plays |

Each rung has its scripted shooter as the ceiling and its untrained tank as the floor, measured before training.

### 5. Public docs

`docs/neural_architecture.md`, `docs/ARCHITECTURE.md` and `docs/USAGE.md`, in the commit of each change.

## Tests

- One variable per training, on the seeds fixed in Open; a difference counts beyond the spread between seeds.
- The rule of a rung is written before its first run and applied as written.
- A rung that fails after its named variables are exhausted goes back to the developer, not to the next rung.
