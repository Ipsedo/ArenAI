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
| With images, the turret does not turn to a target behind it | target over 90° off: the side is readable at the memory's output (0.80 / 0.79, chance 0.5), the turret command is at 0.52 / 0.54, up from 0.31 / 0.39 at save_5; one control failed, no conclusion by its rule | `.claude/knowledge/comparisons/2026-12-30_idle-duel-target-side.md` |
| Turning to the target behind pays only as a whole | save_10, 2304 duels: whole turn +0.100 ± 0.012 of the pay left on arrival, a shift of 0.3 toward the side −0.003 ± 0.014 | `.claude/knowledge/comparisons/2026-12-30_idle-duel-turn-pay.md` |
| With images, 50–100° off, the panorama does turn the turret to the right side; a turn always made the same way covers it | 60–80° off, save_10: push of the panorama +0.33 / +0.23, one-way turn −0.45 / +0.45, larger by 0.21 / 0.15 when the target is not in the camera | `.claude/knowledge/comparisons/2026-12-30_idle-duel-camera-panorama.md` |
| With images, over 110° off, the turret command does not read a side the memory holds | side at the memory's output 0.90 / 0.89, at the command 0.48 / 0.47 (chance 0.5) | same note |

Not established: what makes the image agent turn one way when the same pay teaches the right side to the agents given the angle.

## Open

| piece | step | gate |
|---|---|---|
| the number of seeds of the later rungs (proposed: 3) | 3 | training |
| the reward of the baseline (proposed: hit, kill, death, nothing else) | 3 | formulation |
| the panorama: added only if a target outside the camera's view is not found without it | 4 | formulation |
| the memory cell: kept only if it beats the memoryless network on a rung | 3 | formulation |
| the plan `2026-12-25_one-solution-per-game-problem.md`: deleted, or kept beside this one | now | — |

## Steps left

### → 2. Why the turret does not learn the side of a target behind

With images, save_10 of 014 and 015: over 90° off, the whole turn to the right side pays and a little more command toward it
does not, so more index does not lead there (`.claude/knowledge/comparisons/2026-12-30_idle-duel-turn-pay.md`). The side reaches the
memory and the turret command does not read it (`2026-12-30_idle-duel-camera-panorama.md`, same folder): the learning signal of the turn.

- Lead, not established: the memory holds a target behind as the opposite of one ahead on the same side, so the turn learned ahead
  is wrong behind. To separate: the lesson learned ahead makes the mirror by itself, or the pay received behind does.
- Idea round on the turn, five viewpoints, 22 designs, 6 mechanisms (`2026-12-30_ideas-turn-to-target-behind.md`, same folder). Two
  stand, neither tested: a turret gesture held 1 s (to test by playing saves), births that open outward from the gun axis (only a
  training tests it; it would make things worse if the lead above is true).
- Then the developer's choice of the piece to change, through the formulation gate, and a training of the duel with images, one
  variable, against 014 and 015.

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
