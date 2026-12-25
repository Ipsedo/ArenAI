# The emptied reserve: where the opening's shells go, and where the trigger is trained (2026-12-25)

Step 1 of `.claude/plans/2026-12-25_one-solution-per-game-problem.md`, readings on exports and CSVs already on disk, no
launch. Binaries of the exports: those of their own notes. One seed per run.

## Verdict

- **In game the emptied reserve is the fire off target, not on target.** In the first 10 s every run fires at the
  comparable rate on an enemy (3 to 6 shells per second at side 500); 588 and 590 fire as fast in the void (5.2–5.3, the
  cooldown's ceiling), 591 1.2–1.8, 580 1.5 → 0.4 and 570 1.0 → 0.3 as they train.
- **Hits per shell do not decide whether the trigger learns to hold.** In training 590 lands 0.35–0.37 hit per shell
  from 135 k to 351 k and its episodes stay at 12–14 s, fire 1.9–2.3 per second, to 405 k; 591, same sides and guns north,
  leaves the dump at 0.32–0.35 (351–405 k); 587 leaves it at 0.23–0.27.
- **Lead, not a cause:** born laid, an armed tank is seldom off target (0.10–0.12 of 588's armed decisions at 20° or
  more) and a shot there costs nothing; guns north it is 0.16–0.51 and the shot there reads null to negative (570
  save_9: −0.136 ± 0.053). The unmeasured link: the same reading on the 590 / 591 pair.

## The opening in game matches

`game-match/scripts/opening_fire.py`, first 10 s, 8 matches, mean ± sd over matches, side 500. The void is a gun line
32 m or more off the enemy closest to its axis; on target is under 3 m. Known answer: the plan's four pooled readings
come back equal (588 save_5 5.40 / 5.22, 591 save_8 4.62 / 0.46, 580 save_26 4.05 / 0.07, 570 save_36 2.51 / 0.09, over
the whole match, void rates there mixing the opening and the rest).

| checkpoint | dry at 10 s | shells fired per tank | hit per shell | shells/s on target | shells/s in the void | tanks firing 0–2 shells |
|---|---|---|---|---|---|---|
| 588 save_5 | 1.00 | 12.0 ± 1.3 | 0.08 ± 0.05 | 6.1 ± 1.8 | 5.22 ± 0.05 | 0.00 |
| 588 save_11 | 1.00 | 13.2 ± 2.3 | 0.11 ± 0.07 | 4.6 ± 1.2 | 5.26 ± 0.07 | 0.00 |
| 590 save_11 | 0.99 ± 0.02 | 13.4 ± 1.0 | 0.13 ± 0.03 | 5.3 ± 0.5 | 5.29 ± 0.10 | 0.00 |
| 591 save_5 | 0.83 ± 0.11 | 10.5 ± 1.2 | 0.07 ± 0.03 | 4.8 ± 0.8 | 1.76 ± 0.66 | 0.04 ± 0.05 |
| 591 save_8 | 0.59 ± 0.14 | 12.4 ± 1.1 | 0.26 ± 0.07 | 4.6 ± 0.3 | 1.25 ± 0.30 | 0.27 ± 0.13 |
| 591 save_11 | 0.78 ± 0.08 | 14.3 ± 1.9 | 0.21 ± 0.05 | 4.6 ± 0.4 | 1.79 ± 0.49 | 0.05 ± 0.07 |
| 580 save_5 | 0.65 ± 0.16 | 12.3 ± 3.1 | 0.17 ± 0.05 | 3.8 ± 1.3 | 1.48 ± 0.48 | 0.12 ± 0.10 |
| 580 save_11 | 0.58 ± 0.18 | 13.3 ± 3.2 | 0.25 ± 0.06 | 4.8 ± 0.4 | 0.99 ± 0.54 | 0.19 ± 0.13 |
| 580 save_26 | 0.30 ± 0.12 | 12.4 ± 2.3 | 0.33 ± 0.07 | 4.5 ± 0.4 | 0.38 ± 0.18 | 0.30 ± 0.11 |
| 570 save_5 | 0.61 ± 0.11 | 11.8 ± 2.1 | 0.18 ± 0.05 | 4.7 ± 0.6 | 1.03 ± 0.33 | 0.12 ± 0.08 |
| 570 save_9 | 0.37 ± 0.14 | 9.6 ± 1.9 | 0.24 ± 0.08 | 3.2 ± 0.8 | 0.56 ± 0.26 | 0.34 ± 0.12 |
| 570 save_19 | 0.31 ± 0.09 | 11.8 ± 2.5 | 0.30 ± 0.06 | 3.7 ± 0.6 | 0.62 ± 0.24 | 0.25 ± 0.13 |
| 570 save_36 | 0.17 ± 0.12 | 10.4 ± 2.4 | 0.35 ± 0.08 | 3.2 ± 0.8 | 0.32 ± 0.20 | 0.34 ± 0.09 |
| 575 save_41 | 0.30 ± 0.10 | 8.6 ± 3.3 | 0.28 ± 0.08 | 4.4 ± 0.7 | 0.54 ± 0.22 | 0.35 ± 0.12 |

At side 1000 the guns are on target on 0.00–0.02 of the opening (0.81–0.86 in the void): the on-target rate has sds of
1 to 5 and says nothing; void rates: 588 5.26 ± 0.06, 590 5.24 ± 0.10, 591 saves 5 / 8 / 11 1.73 / 0.79 / 1.42, 580
save_5 → save_26 1.54 → 0.51, 570 save_5 → save_36 1.29 → 0.33, 575 save_41 0.56.

- The shells fired per tank in 10 s do not separate the runs (8.6–14.3): a hit gives 2 back. The reserve holds by hits
  per shell and by the tanks that find nobody and hold (0 of them on 588 and 590, a third on 570 and 575).

## Where the trigger is trained

`rl-hypothesis/scripts/fire_push_by_angle.py`, sampled probes, armed decisions, gun angle off the best enemy; pay = fire
− hold in discounted reward to the episode's end (γ 0.998), ± se over episodes; push = share × p(1 − p) × pay, the
band's part of the gradient on a trigger common to all armed decisions, × 1000. Same pay and counts as
`fire_vs_hold.py` on 588 save_1.

| export (side, spawn, episodes) | share of armed decisions at 20° or more | fire probability under 5° / at 20° or more | pay of a shot under 5° | pay of a shot at 20° or more | push, all angles |
|---|---|---|---|---|---|
| 588 save_1 (550, born laid, 64) | 0.10 | 0.77 / 0.76 | +0.119 ± 0.031 | +0.043 ± 0.028 | +10.9 ± 3.4 |
| 588 save_2 (550, born laid, 64) | 0.10 | 0.79 / 0.77 | +0.375 ± 0.039 | +0.096 ± 0.036 | +38.8 ± 4.1 |
| 588 save_5 (550, born laid, 64) | 0.12 | 0.91 / 0.86 | +0.444 ± 0.056 | +0.170 ± 0.061 | +28.4 ± 3.2 |
| 588 save_5 (1000, born laid, 64) | 0.10 | 0.87 / 0.79 | +0.629 ± 0.043 | +0.024 ± 0.031 | +43.8 ± 3.1 |
| 588 save_5 (550, guns north, 64) | 0.23 | 0.87 / 0.78 | +0.518 ± 0.050 | +0.041 ± 0.028 | +31.0 ± 3.0 |
| 582 save_5 (550, guns north, 64) | 0.39 | 0.67 / 0.65 | +0.022 ± 0.010 | +0.012 ± 0.008 | +2.8 ± 1.1 |
| 580 save_7 (550, guns north) | 0.24 | 0.62 / 0.36 | +1.210 ± 0.194 | +0.023 ± 0.153 | +97.7 ± 23.6 |
| 580 save_7 (1000, guns north) | 0.30 | 0.41 / 0.39 | +0.015 ± 0.028 | −0.060 ± 0.032 | −4.3 ± 2.6 |
| 580 save_11 (1000, guns north) | 0.51 | 0.40 / 0.14 | +0.402 ± 0.158 | −0.046 ± 0.032 | +7.4 ± 4.6 |
| 570 save_4 (500, guns north) | 0.20 | 0.59 / 0.45 | +0.677 ± 0.080 | −0.063 ± 0.066 | +64.0 ± 10.8 |
| 570 save_9 (500, guns north, 24 decor shapes, 24) | 0.20 | 0.49 / 0.25 | +1.092 ± 0.087 | −0.136 ± 0.053 | +98.0 ± 8.4 |
| 570 save_19 (500, same, 24) | 0.28 | 0.33 / 0.06 | +1.529 ± 0.153 | −0.112 ± 0.117 | +58.5 ± 5.9 |

Exports without an episode count hold 4 to 8. Also read, undecided (4 episodes, se 0.06–0.30): 579 save_5, 584 saves
1–6, 587 save_4, 580 saves 1 and 11 (side 550).

- The off-target shot costs beyond 2 se in one export only (570 save_9). In 588 it never costs, in either spawn, and
  its pay is positive beyond 2 se on two saves at side 550.
- Moving 588 save_5 to the guns-north spawn doubles the off-target share and does not make the shot cost: at a fixed
  policy the spawn changes which situations are met, not their pay.
- 582, which never hits, raises its trigger to 0.65 at every angle by save_5 with a pay of +0.006 to +0.022: the first
  rise does not need hits.
- Scope: the pay is the return played, not the trainer's GAE advantage; sides, code and episode counts differ between
  runs.

## Training curves, 27 k windows

| run, difference | hit per shell, episode seconds, shots/s at 135 k | at 297 k | at 405 k | at 513 k |
|---|---|---|---|---|
| 580 (curriculum) | 0.29, 15, 1.51 | 0.38, 27, 1.41 | 0.39, 55, 0.79 | 0.36, 48, 0.65 |
| 588 (sides 500–1000, born laid) | 0.25, 10, 1.91 | 0.27, 10, 2.17 | 0.27, 9, 2.17 | 0.27, 10, 2.04 |
| 590 (sides 250–445, born laid) | 0.35, 12, 2.10 | 0.37, 14, 2.15 | 0.32, 13, 1.89 | stopped |
| 591 (sides 250–445, guns north) | 0.24, 11, 1.83 | 0.32, 15, 1.74 | 0.35, 28, 1.06 | 0.40, 51, 0.87 |

587 (584 with the critic's λ at 0.995, mean side 420–640 m from 162 k): 0.24, 21 s, 0.98 at 297 k, 28–32 s and 0.80 to 378 k.
Episode seconds of 570–579 obey another end rule and do not compare.

- 591 passes 580's 135 k → 405 k path about 100 k later; its next match reading (save_19) is the test of these curves
  in the game.
