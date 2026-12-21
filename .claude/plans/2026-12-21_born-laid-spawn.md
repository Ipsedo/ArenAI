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

The game's spawn does not change.

Premise probe: run 584's archive folder, `probes/save_0_save_5_prelaid.md`, instrument
`arenai_agent_probe --prelay_steps --prelay_offsets --max_steps` (`docs/USAGE.md`), a servo on
the nearest enemy with a flat-fire drop, not the built lay.

## Open

| piece | gate | options to put |
|---|---|---|
| O5 the probe on the built world | behaviour | `arenai_agent_probe` calls `reset` (gun as built). The known-answer and premise probes need `reset_laid` with every offset at 0° and with the drawn offsets: an option naming the spawn (as built, laid at 0°, laid at the drawn offsets); `--prelay_steps` and `--prelay_offsets` kept beside it or removed |
| O4 the training | training | hypothesis, single variable, reference 582 (`952d78a9`), rule, stopping point, cost (582: 20.4 k index per hour) |

## Steps left

1. **→ O5**, then its code in `arenai_agent/probe/probe.cpp` and `docs/USAGE.md`. Skill
   `final-check`.
2. Known-answer probe, then the premise at 32 tanks (launch gate): see Tests.
3. O4, then hand the developer the binary and the command; archive folder through
   `run_identity.py` while the run is live.
4. Read the run (skills `analyze-run`, `probe-checkpoint`, `game-match`), apply the rule, write
   the verdict in the run's folder, update the decisions row. The commit that does it deletes
   this file.

## Tests

- **Known answer**, fresh network in the built world with every offset at 0°: hits per
  tank-episode at least the premise probe's 0.23 (16 tanks, side 1000, nearest enemy even when
  masked). Stop if not met.
- **Premise at 32 tanks**, fresh network, the drawn offsets: hits per tank-episode against 582
  save_0's 0.031–0.070 under the north-facing spawn (`probes/hit_signal.md` of run 582). Computed
  at 16 tanks: ≈ 0.09.
- **Training rule**, to put through O4. The born-laid spawn gifts hits, so learning is read under
  the unchanged spawn: standard probe and game match, never the training CSV's `hit`. Reference
  figures: 582 at the random-hit floor to 136 k (hit 0.006, kill 0); game match 584 save_6, sides
  1000 / 500: tanks without a hit 0.96 / 0.66, dry at 10 s 0.64 / 0.77; 570 save_36: dry at 10 s
  0.12 / 0.17. Recorded on the inference checkpoints and left to the training: the reserve fired
  by 3 s, the lay not held 1 s after the hand-over.
- To know when reading the run: the lay brakes the tanks for 3 s, so 0.11–0.13 of them roll above
  0.1 m/s at the first observation against 0.29–0.32 under `reset`.
