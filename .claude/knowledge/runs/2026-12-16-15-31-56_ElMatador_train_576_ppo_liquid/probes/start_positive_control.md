# Positive control of the start evaluator's turn and lay cells (2026-12-16)

**At the start, an oracle aim income passes the flank-turn cells on both arenas (+5.4 to +10.4 se) and fails every
fine-lay cell (≤ +1.6 se). The start evaluator reads the turn; it cannot credit a fine lay whatever the reward:
those cells are dropped from the re-test.**

Plan `2026-12-16_start-evaluator-retest`, decision E3: a turn or lay cell is read only if the oracle passes it on both
exports.

## Setup

- Exports and advantage of `start_evaluator_validation.md`: 576 save_0, side 500, 200 episodes, `nodecor` / `decor`;
  GAE(0.998, 0.95) on r / σ_R with the untrained critic; the corrected lay one step on the TD error.
- Oracle reward at every decision: $r_t = -\lvert y_{t+1}\rvert / 180$, $y$ the exported bearing of the nearest enemy
  (deg).
- Rule: all episodes > +2 se, both halves > 0; a turn / lay cell passes on itself or its held version.
- Script: `.claude/skills/rl-hypothesis/scripts/start_positive_control.py` (10 s).

## Credit (se: all episodes / even / odd)

| cell | nodecor | nodecor held | decor | decor held | kept |
|---|---|---|---|---|---|
| flank turn 0–60 m | **+7.0 / +4.2 / +5.7** | +7.5 | **+5.8 / +3.9 / +4.3** | +5.4 | yes |
| flank turn 60–100 m | **+8.4 / +6.6 / +5.3** | +10.4 | **+7.4 / +5.4 / +5.0** | +6.9 | yes |
| fine lay 0–60 m | +0.1 / −0.9 / +0.9 | −0.4 | +0.5 / +0.2 / +0.4 | −0.6 | no |
| fine lay 60–100 m | +0.4 / −0.1 / +0.8 | +1.1 | +0.3 / +0.4 / −0.1 | +0.2 | no |
| fine lay one step 0–60 m | −1.4 / +0.8 / −3.0 | — | −1.5 / +1.3 / −3.2 | — | no |
| fine lay one step 60–100 m | +1.6 / +2.2 / +0.3 | — | +0.2 / +0.3 / −0.0 | — | no |

## Reading

- Established: on an untrained policy the turn cells have power, the fine-lay cells do not, even the one-step reading
  under the most direct aim reward. The +2.8 / +3.7 se of 576's potential on the one-step lay
  (`start_evaluator_validation.md`) is therefore not a reading of the evaluator.
- Cells kept for the re-test: aligned shot < 2°, < 100 m (validated), flank turn 0–60 and 60–100 m.
- Limits: one export per arena, one untrained network; yaw one frame late.
