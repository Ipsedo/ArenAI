# 589 save_3 — what a shot earns against a held shell, read on the probe exports

2026-12-22 18:30, offline reading of existing exports (no launch): 589 `save_3_side{550,1000}_sh10` (probe note
`save_3.md`), and as reference 588 `save_{3,5}_side550_built_32ep`, `save_5_side1000_built_32ep` (game's spawn,
10 shells for all, 32 tanks, 32 episodes, sampled). Run 589 stopped by the developer at index 127 658 (18:19), after
the early-stop condition; last save save_4.

Method. Decision export joined to `_rewards.csv` on (episode, step, tank). Per armed decision (can fire, shells
left), $G_t = \sum_{k \ge 0} \gamma^k r_{t+k}$ to the end of the episode, $\gamma$ = 0.998, $r$ the tank's exported
reward (events + aim-potential shaping, the all-dry end pay included). The action is sampled, so within an angle
bucket « fired » against « held » is a draw of the policy: fire − hold = mean $G$ of the decisions that fired minus
mean $G$ of those that held, ± se of the difference. Balance of the two groups: 589 s3 side 550 p_fire 0.703 / 0.670,
shells and step equal; 588 s5 side 550 p_fire 0.849 / 0.760, step 20.6 / 15.5 (less balanced). Known answers: fire
label shuffled, 200 draws, −0.0003 ± 0.0072 (589 s3) and −0.0005 ± 0.036 (588 s5); 588's aligned shots, which hit,
read +0.29 to +0.62.

| fire − hold, discounted reward to the episode's end | < 5° | 5–20° | 20° or more | all armed |
|---|---|---|---|---|
| 589 s3, side 550 | −0.008 ± 0.018 | +0.001 ± 0.009 | +0.001 ± 0.007 | −0.003 ± 0.007 |
| 589 s3, side 1000 | −0.001 ± 0.009 | +0.004 ± 0.007 | −0.014 ± 0.006 | −0.007 ± 0.004 |
| 588 s3, side 550 | +0.292 ± 0.056 | −0.079 ± 0.051 | +0.012 ± 0.037 | +0.207 ± 0.033 |
| 588 s5, side 550 | +0.623 ± 0.064 | +0.115 ± 0.053 | +0.034 ± 0.032 | +0.498 ± 0.033 |
| 588 s5, side 1000 | +0.211 ± 0.036 | +0.015 ± 0.014 | +0.010 ± 0.020 | +0.097 ± 0.014 |

Counts per cell 869–7 519 decisions (589 s3: fired 3 086–3 933, held 1 170–1 727 per bucket).

| what a tank collects | 589 s3, 550 | 589 s3, 1000 | 588 s5, 550 | 588 s5, 1000 |
|---|---|---|---|---|
| reward on the episode's last step (all-dry end, potential closed to 0) | 0.494 | 0.526 | 0.477 | 0.481 |
| mean reward on every other decision | 0.0015 | −0.0000 | 0.0097 | 0.0021 |
| share of the collected reward paid on the last step | 0.88 | 1.00 | 0.35 | 0.78 |
| reward on a step with a hit | 0.383 (n 169 rows) | 0.363 (n 23) | 0.422 | 0.427 |
| critic, value − value with one shell less (scaled-return units), armed decisions | −0.0002 ± 0.0008 sd | −0.0002 ± 0.0008 sd | −0.0001 ± 0.0016 sd | −0.0002 ± 0.0015 sd |

Reading:

- Established on these saves: 20° or more off the target, a shot earns the same as a held shell (four cells within
  1.1 se of 0; 589 s3 side 1000 at −2.3 se, −0.014). Nothing measurable is lost by firing off target; the critic's
  input path prices a shell at 0.
- Established: in 588 the aligned shot earns +0.21 to +0.62 (5–10 se); in 589 s3 it earns nothing measurable
  (hit per shell 0.018 / 0.003), and over all armed decisions fire − hold is 0 within noise.
- Structural (code at `e22cc523`): no reward term for a shell fired or wasted.
- Not measured: fire − hold over 589's index 0–60 k, where the trigger went from 0.12 to 0.5, and under the
  training's own spawn and reserves (saves 0–2 not probed); the entropy bonus's push on the fire logit at 0.1; a
  gradient attribution on the fire head. A lead, not a cause: « a shot never loses, an aligned shot pays, so the
  level rises at every angle ».

## Correction, 2026-12-25

The table « fire − hold » above is void.
The fire probability follows the situation inside an angle band, and the mean difference between fired and held decisions reads that: on 588 save_5 (550, born laid) it gives +0.40 ± 0.06 under 5° for shots
redrawn at random with the same probability, which have no consequence. The shuffled labels did not catch it: they
erase the link between the situation and the probability. Read from the shot's own draw (`fire_vs_hold.py`, repaired;
method in `comparisons/2026-12-25_opening-fire-and-trigger-push.md`):

| fire − hold | < 5° | 5–20° | 20° or more |
|---|---|---|---|
| 589 s3, side 550 | −0.016 ± 0.018 | −0.003 ± 0.009 | −0.003 ± 0.005 |
| 589 s3, side 1000 | −0.003 ± 0.009 | +0.001 ± 0.007 | −0.009 ± 0.006 |
| 588 s3, side 550 | −0.017 ± 0.047 | −0.103 ± 0.047 | +0.004 ± 0.027 |
| 588 s5, side 550 | +0.000 ± 0.050 | −0.025 ± 0.045 | +0.017 ± 0.037 |
| 588 s5, side 1000 | −0.026 ± 0.033 | +0.007 ± 0.010 | −0.001 ± 0.018 |

- Stands: at 20° or more a shot earns the same as a held shell, in the five cells.
- Falls: « in 588 the aligned shot earns +0.21 to +0.62 ». On these exports it reads within 1 se of a held shell; on
  256 episodes at the training's spawn, +0.06 ± 0.02.
- The table « what a tank collects » is untouched.
