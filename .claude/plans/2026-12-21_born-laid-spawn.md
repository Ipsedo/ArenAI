# Plan — born-laid training spawn

## Goal

A training run of the born-laid spawn exists, launched by the developer, read against run 582
by a rule written beforehand, and its verdict is in the archive with the status of the
`docs/decisions.md` row of 2026-12-21 updated.

## Decided

Formulation gate, 2026-12-21, principle only (`docs/decisions.md`, row 2026-12-21, holds the
formulas):

| piece | answer |
|---|---|
| target of the lay | the nearest living enemy whose arc clears the scenery, low arc else high; none reachable ⟹ gun as spawned |
| initial offset | yaw only, log-uniform from 0.1° to 180°, side drawn; elevation on the arc |
| world | the game's sides, 32 tanks: spawn side uniform in [500, 1000] each episode, no spawn curriculum |
| reward | unchanged: events + aim potential |

The game's spawn does not change.

Premise probe: run 584's archive folder, `probes/save_0_save_5_prelaid.md`. Instrument:
`arenai_agent_probe --prelay_steps --prelay_offsets --max_steps` (`docs/USAGE.md`). Its reading
script was disposable; the note defines every quantity.

## Open

| piece | gate | options to put |
|---|---|---|
| O1 how a tank receives its gun direction at spawn | shared surface (skill `design-gate`) | the model builds turret and canon already turned; or the aim set point is given at reset and the physics advances until the hinges reach it, before the first observation (turret 6° per frame, canon 2.4° per frame). To settle with it: the lay is computed on the tanks' positions after their 3 m drop or before; the launch direction lives in the anonymous namespace of `aim_error.cpp`, which returns an angle only |
| O2 options and defaults of the world | behaviour | spawn side options and defaults as commit `965f9d26` (`--min_spawn_side` 500, `--max_spawn_side` 1000); the spawn curriculum, its peeked-bin opening (`0fb0cc2d`), its CLI and its `p_bin_*` columns removed or kept; offset bounds as constants or options; `--nb_tanks` stays 32 |
| O3 critic λ of the run | behaviour | `--critic_gae_lambda` 0.995 is a provisional default (run 587, no game match); 0.95 is run 582's and the last one played. With 0.95 the run differs from 582 by the spawn lay alone |
| O4 the training | training | hypothesis, single variable, reference 582 (`952d78a9`), rule, stopping point, cost (582: 20.4 k index per hour) |

## Steps left

1. **→ O1** through skill `design-gate`. Read first: `arenai_model/src/tank/jolt_tank.cpp`
   (`lay_gun_on_canon`), `parts/gun_laying.{h,cpp}`, `parts/turret.cpp`, `parts/canon.cpp`;
   `arenai_core/src/environment.cpp` (`reset_physics`, `clears_scenery`);
   `arenai_agent/src/core/train_environment.cpp` (`on_reset_physics`, `aim_potentials`),
   `aim_error.{h,cpp}`. `arenai_model` carries no training-only signal.
2. O2 and O3, one question each.
3. Code, the validated pieces only: the world (`git show 965f9d26 952d78a9` as the earlier form,
   `f983b816` as what restored the curriculum), the spawn lay, their unit tests.
   `docs/ARCHITECTURE.md` and `docs/USAGE.md` in the same commit. Skill `final-check`.
4. Known-answer probe, then the premise at 32 tanks (launch gate): see Tests.
5. O4, then hand the developer the binary and the command; archive folder through
   `run_identity.py` while the run is live.
6. Read the run (skills `analyze-run`, `probe-checkpoint`, `game-match`), apply the rule, write
   the verdict in the run's folder, update the decisions row. The commit that does it deletes
   this file.

## Tests

- **Unit**: after a reset, each laid gun is within 0.05° of its drawn yaw offset and on its arc's
  elevation; over many resets the shares within 0.5° / 2° / 10° are 0.21 / 0.40 / 0.61; a tank
  with no reachable enemy keeps the spawn direction; the desktop game's spawn is unchanged.
- **Known answer**, fresh network in the built world with every offset forced to 0°: hits per
  tank-episode at least the probe's 0.23 (16 tanks, side 1000, nearest enemy even when masked).
  Stop if not met.
- **Premise at 32 tanks**, fresh network, the validated offset law: hits per tank-episode against
  582 save_0's 0.031–0.070 under the north-facing spawn (`probes/hit_signal.md` of run 582).
  Computed at 16 tanks: ≈ 0.09.
- **Training rule**, to put through O4. The born-laid spawn gifts hits, so learning is read under
  the unchanged spawn: standard probe and game match, never the training CSV's `hit`. Reference
  figures: 582 at the random-hit floor to 136 k (hit 0.006, kill 0); game match 584 save_6, sides
  1000 / 500: tanks without a hit 0.96 / 0.66, dry at 10 s 0.64 / 0.77; 570 save_36: dry at 10 s
  0.12 / 0.17. Recorded on the inference checkpoints and left to the training: the reserve fired
  by 3 s, the lay not held 1 s after the hand-over.
