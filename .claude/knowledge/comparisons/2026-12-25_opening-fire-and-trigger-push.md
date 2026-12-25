# The emptied reserve: where the opening's shells go, and where the trigger is trained (2026-12-25)

Step 1 of `.claude/plans/2026-12-25_one-solution-per-game-problem.md`. Exports already on disk, plus eleven probes of
590 and 591 launched 2026-12-25 20:32 – 21:34 (probe built at `f45ea353`, side 350, 32 tanks, sampled). One seed per run.

## Verdict

- **In game the emptied reserve is the fire off target, not on target.** In the first 10 s every run fires at the
  comparable rate on an enemy (3 to 6 shells per second at side 500); 588 and 590 fire as fast in the void (5.2–5.3, the
  cooldown's ceiling), 591 1.2–1.8, 580 1.5 → 0.4 and 570 1.0 → 0.3 as they train.
- **Hits per shell do not decide whether the trigger learns to hold.** In training 590 lands 0.35–0.37 hit per shell
  from 135 k to 351 k and its episodes stay at 12–14 s, fire 1.9–2.3 per second, to 405 k; 591, same sides and guns north,
  leaves the dump at 0.32–0.35 (351–405 k); 587 leaves it at 0.23–0.27.
- **The runs that learn to hold are those whose played return pushes the trigger down**: 591 −5.8 ± 1.3 and 570
  −8.0 ± 2.4 (× 1000, pooled over exports), against 588 +1.2 ± 0.6 and 590 −1.0 ± 1.3; 590 and 591 differ by 2.6 se.
  Read after the fact, not under a rule.
- **At a trigger near its ceiling a held shell is not kept.** On 588 and 590 it leaves at the next decision, 0.1 s
  later, still 20° or more off in 0.90–0.96 of the cases, and an off-target decision weighs 3 to 4 times less in the
  lesson than on 591.
- **The lead « born laid, the off-target shot is rare and free » is not carried.** Its price does not separate 590
  (−0.086 ± 0.043) from 591 past save_5 (−0.112 ± 0.022), and each policy put under the other's spawn keeps its trigger.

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

`rl-hypothesis/scripts/fire_push_by_angle.py`, sampled probes, armed decisions, gun angle off the best enemy, discounted
reward $G$ to the episode's end (γ 0.998). The shot is a draw of probability $p$, so its pay is read from the draw alone:

$$\text{pay} = \frac{\sum (f - p)(G - b)}{\sum p(1 - p)}$$

$f$ = 1 if fired, $b$ the linear fit of $G$ on $p$, $p^2$, shells, angle, step and critic value in the band; ± se over
episodes. Push = share × p(1 − p) × pay summed over the bands, × 1000: its sign says whether a trigger that does not
read the angle goes up or down. Known answer: shots redrawn at the same $p$ read zero within their sd in every cell. The
mean of fired minus held decisions fails it (+0.40 on 588 save_5 under 5°, −0.61 on 591 save_19 at 20° or more).

| export (side, spawn, episodes) | share of armed decisions at 20° or more | fire probability under 5° / at 20° or more | pay of a shot under 5° | pay of a shot at 20° or more | push, all angles | a shell held at 20° or more: time to the next shot, share still off |
|---|---|---|---|---|---|---|
| 588 save_1 (550, born laid, 64) | 0.10 | 0.77 / 0.76 | +0.051 ± 0.029 | +0.042 ± 0.025 | +3.1 ± 3.2 | 0.1 s, 0.95 |
| 588 save_2 (550, born laid, 64) | 0.10 | 0.79 / 0.77 | +0.035 ± 0.030 | +0.010 ± 0.034 | +0.8 ± 3.2 | 0.1 s, 0.93 |
| 588 save_5 (550, born laid, 256, the free tanks) | 0.11 | 0.91 / 0.87 | +0.061 ± 0.023 | −0.021 ± 0.021 | +2.1 ± 1.3 | 0.1 s, 0.95 |
| 588 save_20 (550, born laid, 192, the free tanks) | 0.12 | 0.97 / 0.88 | +0.046 ± 0.037 | −0.022 ± 0.022 | +0.6 ± 0.7 | 0.1 s, 0.92 |
| 588 save_5 (1000, born laid, 64) | 0.10 | 0.87 / 0.79 | +0.083 ± 0.032 | −0.027 ± 0.024 | +3.5 ± 2.3 | 0.1 s, 0.93 |
| 588 save_5 (550, guns north, 64) | 0.23 | 0.87 / 0.78 | −0.020 ± 0.038 | −0.003 ± 0.022 | −2.2 ± 2.4 | 0.1 s, 0.96 |
| 582 save_5 (550, guns north, 64) | 0.39 | 0.67 / 0.65 | +0.007 ± 0.010 | −0.000 ± 0.004 | +0.2 ± 0.8 | 0.1 s, 0.97 |
| 580 save_7 (550, guns north, 4) | 0.23 | 0.62 / 0.36 | −0.067 ± 0.077 | +0.016 ± 0.071 | +10.1 ± 16.3 | 0.2 s, 0.76 |
| 580 save_7 (1000, guns north, 4) | 0.30 | 0.41 / 0.39 | +0.039 ± 0.017 | −0.015 ± 0.015 | +0.9 ± 1.6 | 0.2 s, 0.76 |
| 580 save_11 (1000, guns north, 4) | 0.51 | 0.40 / 0.14 | +0.045 ± 0.031 | +0.019 ± 0.028 | +1.9 ± 2.5 | 0.7 s, 0.87 |
| 570 save_4 (500, guns north, 8) | 0.20 | 0.58 / 0.45 | −0.114 ± 0.141 | −0.112 ± 0.058 | −22.9 ± 15.3 | 0.2 s, 0.87 |
| 570 save_9 (500, guns north, 24 decor shapes, 24) | 0.20 | 0.49 / 0.25 | −0.054 ± 0.039 | −0.069 ± 0.034 | −10.7 ± 4.1 | 0.3 s, 0.77 |
| 570 save_19 (500, same, 24) | 0.28 | 0.33 / 0.06 | −0.006 ± 0.074 | −0.168 ± 0.078 | −5.9 ± 3.1 | 1.8 s, 0.68 |
| 590 save_8 (350, born laid, 64) | 0.12 | 0.97 / 0.92 | −0.036 ± 0.098 | +0.006 ± 0.100 | −1.7 ± 2.2 | 0.1 s, 0.91 |
| 590 save_11 (350, born laid, 64) | 0.12 | 0.97 / 0.91 | +0.076 ± 0.090 | −0.128 ± 0.115 | +0.2 ± 2.3 | 0.1 s, 0.91 |
| 590 save_8 (350, guns north, 64) | 0.18 | 0.96 / 0.90 | −0.080 ± 0.095 | −0.042 ± 0.068 | −1.8 ± 2.8 | 0.1 s, 0.90 |
| 590 save_11 (350, guns north, 64) | 0.16 | 0.97 / 0.90 | +0.130 ± 0.130 | −0.197 ± 0.085 | −0.9 ± 3.1 | 0.1 s, 0.90 |
| 591 save_5 (350, guns north, 64) | 0.20 | 0.85 / 0.65 | −0.008 ± 0.040 | −0.049 ± 0.035 | −6.2 ± 3.0 | 0.1 s, 0.89 |
| 591 save_8 (350, guns north, 64) | 0.23 | 0.84 / 0.48 | −0.056 ± 0.055 | −0.161 ± 0.038 | −8.5 ± 2.9 | 0.3 s, 0.73 |
| 591 save_11 (350, guns north, 64) | 0.20 | 0.82 / 0.51 | +0.084 ± 0.055 | −0.087 ± 0.044 | −3.9 ± 3.4 | 0.2 s, 0.76 |
| 591 save_15 (350, guns north, 32) | 0.27 | 0.62 / 0.18 | −0.082 ± 0.074 | −0.138 ± 0.087 | −7.6 ± 3.8 | 0.7 s, 0.52 |
| 591 save_19 (350, guns north, 24) | 0.32 | 0.55 / 0.10 | +0.006 ± 0.139 | −0.080 ± 0.077 | −3.2 ± 4.0 | 1.2 s, 0.47 |
| 591 save_8 (350, born laid, 64) | 0.20 | 0.86 / 0.52 | +0.073 ± 0.074 | −0.115 ± 0.055 | −3.1 ± 3.7 | 0.3 s, 0.76 |
| 591 save_11 (350, born laid, 64) | 0.16 | 0.85 / 0.61 | +0.014 ± 0.070 | −0.050 ± 0.056 | −6.6 ± 4.1 | 0.2 s, 0.76 |

| pooled by inverse variance | pay under 5° | pay at 20° or more | push | weight of the decisions at 20° or more, share × p(1 − p) |
|---|---|---|---|---|
| 588 saves 5 and 20, born laid, side 550 | +0.057 ± 0.019 | −0.021 ± 0.015 | +1.2 ± 0.6 (the five born-laid exports) | 0.011 |
| 590, four exports | +0.012 ± 0.050 | −0.086 ± 0.043 | −1.0 ± 1.3 | 0.009 (born laid) |
| 591 saves 8 to 19, both spawns | +0.009 ± 0.028 | −0.112 ± 0.022 | −5.8 ± 1.3 (with save_5) | 0.037 / 0.032 / 0.030 (saves 5 / 8 / 11) |
| 570 saves 4, 9, 19 | | | −8.0 ± 2.4 | 0.047 / 0.032 (saves 4 / 9) |

- Rule of the 590 / 591 pair, written before the launch: the off-target shot rare and free in 590's world, frequent and
  charged in 591's ⟹ the lead stands; read alike ⟹ refuted. Rarer it is (0.12 against 0.20–0.32); free is not
  established (590 born laid −0.052 ± 0.075), nor is the price equal, 590's se being too wide: not carried, not refuted.
- Under the other's spawn, 590 fires off target at 0.90 and 591 at 0.52–0.61, as under their own.
- Scope: the pay is the return played, not the trainer's GAE advantage; sides, code and episode counts differ between
  runs; 580's exports hold 4 episodes and decide nothing.
- What a tank earns when it holds all its off-axis shots, and not one:
  `runs/*_train_588_ppo_liquid/probes/lone_selective_tank.md`.

## Training curves, 27 k windows

| run, difference | hit per shell, episode seconds, shots/s at 135 k | at 297 k | at 405 k | at 513 k |
|---|---|---|---|---|
| 580 (curriculum) | 0.29, 15, 1.51 | 0.38, 27, 1.41 | 0.39, 55, 0.79 | 0.36, 48, 0.65 |
| 588 (sides 500–1000, born laid) | 0.25, 10, 1.91 | 0.27, 10, 2.17 | 0.27, 9, 2.17 | 0.27, 10, 2.04 |
| 590 (sides 250–445, born laid) | 0.35, 12, 2.10 | 0.37, 14, 2.15 | 0.32, 13, 1.89 | stopped |
| 591 (sides 250–445, guns north) | 0.24, 11, 1.83 | 0.32, 15, 1.74 | 0.35, 28, 1.06 | 0.40, 51, 0.87 |

587 (584 with the critic's λ at 0.995, mean side 420–640 m from 162 k): 0.24, 21 s, 0.98 at 297 k, 28–32 s and 0.80 to 378 k.
Episode seconds of 570–579 obey another end rule and do not compare.

- 591 passes 580's 135 k → 405 k path about 100 k later; the game's test of these curves is its match at save_19.
