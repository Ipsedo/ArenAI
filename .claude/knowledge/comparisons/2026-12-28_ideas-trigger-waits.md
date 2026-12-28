# Idea round: what would make the idle duel's trigger wait

2026-12-28, on `outputs/idle_duel_005`–`007_ppo_liquid`, save_1 (10 k) and save_10 (100 k). Piece redesigned: how the
probability to fire is read from the memory cell and updated. Network open for the trigger, by the developer's answer of
the day. Nothing trained.

## Verdict

**None of the four designs passes its removal test. The best one, a step that solves for all decisions at once, keeps
0.4–0.6 of the spill at a usable damping; what stops it is what the cell hands to the trigger. Given « how far from the
target, whichever side » as numbers, the same step brings the spill to 0 at both saves.**

Spill R: move of the trigger's log-odds at 18–60° over its move under 3°, for a push made only by the decisions at 6° or
less, equal pull each. Rule written before the reading: passed at |R| ≤ 0.10, failed above half of today's.
« Failed » speaks of the spill only: `idle_duel_001` learns to wait with R at 0.68 at 10 k and 0.23–0.33 from 40 k on
(`2026-12-28_trigger-cause-retested.md`).

| design (one for every action head) | R save_1 | R save_10 | outcome |
|---|---|---|---|
| today: linear read-out, plain step | 0.66 ± 0.03 | 0.68 ± 0.02 | — |
| natural-gradient read-outs, damping 0.1 | 0.41 ± 0.03 | 0.62 ± 0.03 | failed |
| same, damping 1e-5 (limit) | 0.23 ± 0.02 | 0.41 ± 0.08 | limit not met |
| read-outs on the cell's output minus its mean over armed decisions, constant kept | 0.13 ± 0.05 | 2.63 ± 0.30 | failed at save_10 |
| 64 competing units (softmax, random weights, sharpness 4) | 0.86 ± 0.09 | 1.15 ± 0.23 | failed; units trained by the reward not read |
| fire drawn after the gun command, one read-out for the still gun, one for the slewing gun | 0.63 ± 0.03 | 0.47 ± 0.02 | failed: at save_1 the gun is slewed as fast on target as off (0.22 / 0.29 of full rate) |

save_10 is read on another rollout than the one that built the step; save_1 on the same one (one per seed), so its
figures are optimistic.

## What stops the solve

Built on half of the duels, read on the other half, damping 0.1.

| what the trigger reads | step | R save_1 | R save_10 |
|---|---|---|---|
| cell's output (128) | solve | 0.67 ± 0.15 | 0.64 ± 0.04 |
| 16 main directions of the cell's output | solve | 0.75 ± 0.04 | 0.75 ± 0.03 |
| the five angle columns with their squares and absolute values (16) | solve | −0.01 ± 0.03 | 0.00 ± 0.03 |
| same, drowned in 113 columns of noise | solve | 0.01 ± 0.03 | 0.05 ± 0.03 |
| cell's output and these 16 columns | solve | 0.03 ± 0.05 | 0.18 ± 0.03 |
| the five angle columns as the network receives them | solve | 0.82 ± 0.04 | 0.81 ± 0.03 |
| cell's output and these 16 columns | plain | 0.69 ± 0.04 | 0.69 ± 0.02 |

- Both are needed: the solve, and an angle unfolded in what the trigger reads. Either one alone leaves 0.6–0.7.
- Neither the number of rows nor the 128 dimensions explain the 0.6. R does not fall from 250 to 1050 armed rows
  (save_10: 0.59 / 0.60 / 0.62).
- On target against over 18° off, linear decoding held out, AUC: cell's output 0.79 ± 0.03 / 0.83 ± 0.03; input vector
  with its squares 0.98 ± 0.01 / 0.95 ± 0.03. The « 0.9 and more » quoted before came from run 558.
- The angle columns are a diagnostic: an alignment input is refused in the game (2026-11-03).

## Second reading, chosen after the first

Net push expected at 18–60°, from the fire-less-hold advantage measured per angle class on 1536 duels (`exp.py`), in
units of the on-target push under 3°. It is not the rule and does not lift the verdict.

| design | save_1 | save_10 |
|---|---|---|
| today | +0.045 ± 0.010 | +0.019 ± 0.022 |
| solve, damping 0.1 | −0.091 ± 0.017 | −0.093 ± 0.033 |
| minus the mean, constant kept | −0.188 ± 0.028 | −0.960 ± 0.270 |
| fire after the gun command | +0.045 ± 0.009 | +0.015 ± 0.014 |

The off-target shots outweigh a spill that remains. With the recorded fires instead, 3 and 6 rollouts decide nothing
(under 2 standard errors everywhere for the solve).

Known answers: same pay at every angle, the solve lifts on and off target alike (+0.121 / +0.118); cell's output shuffled
between decisions, no separation (+0.061 / +0.059). An oracle read-out per side of 18° gives R = 0.

## Soundness and precedents

- No flaw found: a positive-definite solve keeps the ascent direction (Kakade 2002; ACKTR, arXiv 1708.05144); fire given
  the drawn gun command has an exact log-probability; a running mean needs the constant corrected when it moves.
- Natural gradient replayed once, on the turret head of 571, dropped. Centred fire logit measured on 588, stopped on
  2026-12-23 by the network refusal. Competing units and fire after the turret: no trace.

## Not established

- Why the cell does not unfold the angle for the trigger: its memory is late (AUC 0.48 in the first 4 decisions at save_1,
  0.88 once settled on the same input); a faster cell alone does not make the replayed trigger wait.
- That a trigger rid of the spill would wait: needs a training.
- The part of the spill through the cell's weights (0.05–0.09) is outside every design above.

`ev=1d0b6ec1 on=network,loss,probe` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
