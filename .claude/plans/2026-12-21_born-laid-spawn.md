# Plan — born-laid training spawn

## Goal

A training run of the born-laid spawn exists, launched by the developer, read against run 582
by a rule written beforehand, and its verdict is in the archive with the status of the
`docs/decisions.md` row of 2026-12-21 updated.

## Decided

`docs/decisions.md`, row 2026-12-21, holds the formulas, the built-world measurements and the
options put. What binds the work left:

| piece | answer | gate |
|---|---|---|
| target of the lay | the nearest living enemy whose low arc clears the scenery; none ⟹ gun as spawned | formulation |
| initial offset | yaw only, log-uniform from 0.1° to 180°, side drawn, constants (`sample_lay_offset`); elevation on the arc | formulation, behaviour |
| the lay | `TrainTankEnvironment::reset_laid`: 3 s of the policy's aim commands after the drop, no precision criterion; `reset` keeps the gun as built | shared surface, behaviour |
| world | 32 tanks, `--min_spawn_side` 500, `--max_spawn_side` 1000, no spawn curriculum | formulation, behaviour |
| reward | unchanged: events + aim potential | formulation |
| critic λ | `--critic_gae_lambda` default 0.95: the run differs from 582 by the spawn lay alone | behaviour |
| the probe's spawn | `arenai_agent_probe --spawn built\|laid\|laid_drawn`, default `built`; the servo pre-lay removed | behaviour |
| the training | against run 582 (`952d78a9`), single variable the training spawn, stop at save_5 (135 k); rule in Tests | training |

The game's spawn does not change.

Premise, fresh network: the servo pre-lay (run 584's archive folder,
`probes/save_0_save_5_prelaid.md`), the built lay at 0° (same folder, `probes/save_0_laid.md`,
known answer met) and the born-laid spawn against the north-facing one at 32 tanks (run 582's
archive folder, `probes/save_0_laid_drawn.md`, premise holds).

## Steps left

1. **→** The developer launches the run (`build/arenai_agent/arenai_agent_train`, tree at
   `966501dd` or later with no change under `arenai_agent/src`, `arenai_model`, `arenai_core`;
   defaults, `ppo_liquid`); archive folder through `run_identity.py` while the run is live.
2. Read the run (skills `analyze-run`, `probe-checkpoint`, `game-match`), apply the rule, write
   the verdict in the run's folder, update the decisions row. The commit that does it deletes
   this file.

## Tests

- **Training rule.** The born-laid spawn gifts hits, so learning is read under the unchanged
  spawn, never on the training CSV's `hit`. Probe `--spawn built`, 32 episodes (1024
  tank-episodes), sides 550 and 1000, at saves 3, 4, 5 of the run and of 582 replayed on the same
  binary. Carried iff at side 1000 the run's hits per tank-episode exceed 582's by 2 se at two
  consecutive saves; refuted iff at save_5 the gap is under 2 se. Side 550 is reported. If
  carried, a game match at save_5 against 582 save_5 (sides 1000 / 500) decides « better in
  game »: tanks without a hit, tanks dry at 10 s.
- Reference figures: 582 under the standard probe (128 tank-episodes), hits at sides 550 / 1000:
  s0 9 / 4, s3 34 / 3, s4 40 / 3, save_5 not probed; CSV at the random-hit floor to 136 k (hit
  0.006, kill 0); 20.4 k index per hour. Game match 584 save_6, sides 1000 / 500: tanks without a
  hit 0.96 / 0.66, dry at 10 s 0.64 / 0.77; 570 save_36: dry at 10 s 0.12 / 0.17. Recorded on the
  inference checkpoints and left to the training: the reserve fired by 3 s, the lay not held 1 s
  after the hand-over.
- To know when reading the run: the lay brakes the tanks for 3 s, so 0.11–0.13 of them roll above
  0.1 m/s at the first observation against 0.29–0.32 under `reset`; an untrained policy scores
  0.56 / 0.27 hits per tank-episode at sides 550 / 1000 under the born-laid spawn (north-facing:
  0.11 / 0.017).
