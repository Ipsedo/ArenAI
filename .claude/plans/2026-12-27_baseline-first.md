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
- Everything else is in question: panorama, reward, memory cell, network, spawn, reserve handling in training,
  opponents, episode end, hyperparameters. A past « validated » is not an argument for a piece.

## What is known

| fact | figure | source |
|---|---|---|
| The learner fails the simplest task: motionless target, 30–60 m, that never fires | 0.54 ± 0.02 hit per shell at 100 k index, a scripted shooter 0.97; still rising from 40 k to 90 k; one seed | `.claude/knowledge/comparisons/2026-12-26_idle-duel.md` |
| Perfect sight does not lift it | angle given as numbers: 0.44 / 0.48 / 0.48 hit per shell at 100 k index, 3 seeds; the trigger fires at every cooldown whatever the angle | same note |
| Waiting pays, sparing shells does not | save_10 of 002–004, born 30° or more off: no shot over 18° off, killed 0.65 → 0.92; perfect aim with the learned trigger, killed 0.92 at 0.64 hit per shell | same note |
| What that training saw | 1.59 M live decisions, half of the 3.2 M stored; 42 816 duels; 9.5 h | `outputs/idle_duel_001_ppo_liquid/duels.csv` |
| The state vector enters unscaled | the six wheels carry 0.75 of its variance, the shells left 0.00008, the cooldown 0.00004; shells swapped between tanks move the encoder's output by 0.02 of its spread, wheel spin by 1.08 | run 591 save_19 (513 k), side 500, 1 episode, 10 119 live rows |
| Trainings are slow | 6–10 decisions per second of wall clock (570, 580, 588, 591), against about 40 when a checkpoint only plays | save times; machine memory |
| Trainings are small | 64 M tank-decisions at most under recent rules (570, 571), dead tanks included, 134 M ever (429); published arena combat from pixels: 384 M and more | `comparisons/2026-12-26_ideas-whole-solution.md`, agent `archivist` |
| Verdicts rest on one seed | no configuration was repeated on purpose; two near-twins reached the same arena side 84 k index apart (564, 565) | agent `archivist` |
| Never varied | scaling of the state vector; opponents other than the learning policy itself (frozen, scripted, past); memory cell against none, all else equal | agent `archivist` |
| Sight alone may not be enough | small network given a noisy angle, event reward, 5 seeds: 0.44 hit per shell and within 1° for 0.10 of the time; a denser reward doubles that time. Its undertraining was not ruled out | `comparisons/2026-12-14_turret_bench_rewards.md` |

Not established: which of these holds the duel at 0.54. Steps 1 and 2 look for it.

## Open

| piece | step | gate |
|---|---|---|
| the scales of the state vector: fixed physical ones, or a running mean and deviation | 2 | formulation |
| the pass mark and the number of seeds of a rung (proposed: hit per shell and killed ≥ 0.80 on two consecutive saves, 3 seeds) | 1 | training |
| the price of a wasted shell in the reward: first piece changed at step 1, its form to be said by the developer | 1 | formulation, then training |
| the reward of the baseline (proposed: hit, kill, death, nothing else) | 3 | formulation |
| the panorama: added only if a target outside the camera's view is not found without it | 4 | formulation |
| the memory cell: kept only if it beats the memoryless network on a rung | 3 | formulation |
| the plan `2026-12-25_one-solution-per-game-problem.md`: deleted, or kept beside this one | now | — |

## Steps left

### → 1. Which piece stops the learner, with perfect sight?

On the bench of `idle_duel_002`–`004` (angle given as numbers, scaled state vector, no image; a disposable
diagnostic, never a candidate agent), one piece changed at a time: reward, memory cell, fire draw, settings. Each
training goes through its gates. The first piece whose change passes the rung names the wall; then step 2.

Area: `arenai_agent/probe/idle_duel.cpp`, measurement code.

### 2. The real inputs, scaled

`idle_duel_001` again with the state vector scaled, that one variable. Passes: the raw vector was the wall. Stays
at 0.60 or under: the images are, and the next variables are the vision encoder and the updates per decision
played, one at a time. Between: more index before any verdict, the curve of `idle_duel_001` still rose.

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
