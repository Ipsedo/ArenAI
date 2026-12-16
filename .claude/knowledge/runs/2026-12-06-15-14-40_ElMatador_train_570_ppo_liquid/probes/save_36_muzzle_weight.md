# Weight of a muzzle-judged shot added to the event reward, removal test on 570 (2026-12-16)

Reward replayed, per tank and decision: $r' = r + w\,f\,(2q - 1)$ — $r$ the run's reward, $f$ the
shells leaving the gun at this decision, $q$ the hit probability of a shell leaving now, $w$ the
weight under test ($\infty$ = the muzzle term alone).

Instrument `.claude/skills/rl-hypothesis/scripts/muzzle_shot_removal.py` (3 s, no launch), on the
sampled probe exports of `outputs/train_570_ppo_liquid/probes/` (train rules, 32 tanks, side 500):
`save_0_side500_feat` (8 episodes), `save_2_side500` and `save_19_side500` (4 episodes each),
`save_36_side500_nolag_ep16_allframes` (16 episodes, true poses). $q$ = hit / shell of the real
shells of the other parity of episodes — at saves 0 / 2 / 19 by angle of the gun line to its best
enemy and distance (lagged exports), at save_36 by the passing distance of the virtual shell and
a blocked arc ([method](save_36_reward_ideas.md), §4). Credit = slope of the trigger's noise on
the critic-free $\lambda$-return of $r'$ ($\gamma$ 0.998, $\lambda$ 0.95), armed decisions, in se
robust inside a tank life, episodes all / even / odd. $H$ = mean reward of a landing decision per
hit. Scope: recorded policies, not retrained.

Rule stated before the reading: $w$ passes iff shots under $q$ 0.3 are charged beyond −2 se at
saves 2 / 19 / 36, shots above $q$ 0.5 stay paid beyond +2 se at save_36, and the mean shell of
saves 0 and 2 is paid 0 or more.

Known answers at save_36: rebuilt gun elevation equal to the exported one (p95 of the gap 0.000°),
rebuilt bearing of the nearest within 0.65° (median); held-out AUC of the hit 0.828; at
$w = \infty$ the credits by level of $q$ of the method note (−21.2 / −17.6 / −2.9 / +3.3 / +7.1).

## The economy of a shell

| | save_0 | save_2 | save_19 | save_36 |
|---|---|---|---|---|
| hit / shell | 0.015 | 0.129 | 0.344 | 0.375 |
| $H$ | 0.42 (39 hits) | 0.46 | 0.49 | 0.47 |
| mean $2q - 1$ at the muzzle | −0.97 | −0.76 | −0.31 | −0.25 |
| largest $w$ paying the mean shell 0 or more | 0.007 | 0.079 | 0.547 | 0.705 |

Mean pay of a shell, hit / shell × $H$ + $w$ × mean($2q - 1$):

| $w$ | save_0 | save_2 | save_19 | save_36 |
|---|---|---|---|---|
| 0 | +0.006 | +0.060 | +0.170 | +0.177 |
| 0.05 | −0.042 | +0.022 | +0.154 | +0.164 |
| 0.07 | −0.062 | +0.007 | +0.148 | +0.159 |
| 0.25 | −0.237 | −0.130 | +0.092 | +0.114 |
| 0.5 | −0.481 | −0.320 | +0.014 | +0.051 |
| 1 | −0.967 | −0.700 | −0.141 | −0.074 |

## Credit of the trigger's noise

Shots under $q$ 0.3 (n 2 834 / 12 361 / 67 532 armed decisions), all / even / odd episodes:

| $w$ | save_2 | save_19 | save_36 |
|---|---|---|---|
| 0 | −1.1 / −0.2 / −1.4 | +0.3 / −0.6 / +0.8 | −1.6 / −1.3 / −1.0 |
| 0.05 | −1.5 / −0.5 / −1.6 | −0.8 / −1.4 / +0.1 | −4.0 / −2.8 / −2.8 |
| 0.07 | −1.7 / −0.7 / −1.7 | −1.2 / −1.7 / −0.2 | −4.9 / −3.3 / −3.6 |
| 0.25 | −2.9 / −1.9 / −2.3 | −5.1 / −4.4 / −2.9 | −12.0 / −7.6 / −9.6 |
| 0.5 | −3.8 / −3.0 / −2.4 | −8.3 / −6.5 / −5.4 | −18.2 / −11.4 / −15.0 |
| 1 | −4.0 / −3.8 / −2.3 | −9.8 / −7.8 / −6.5 | −23.3 / −14.5 / −19.2 |
| $\infty$ | −3.6 / −3.8 / −1.8 | −9.4 / −8.1 / −6.2 | −26.7 / −17.3 / −20.9 |

Shots above $q$ 0.5 at save_36 (n 10 358): +5.7 / +4.5 / +3.7 at $w$ 0, +6.1 / +4.8 / +4.0 at
0.07, +7.5 / +5.9 / +4.9 at 0.5, +8.1 / +6.4 / +5.3 at 1, +7.7 / +5.9 / +5.1 at $\infty$.

## Hit / shell by passing distance of the virtual shell, save_36

| passing distance, m | 0–1 | 1–2 | 2–3 | 3–4 | 4–6 | 6–8 | 8–12 | 12–20 | 20–40 | > 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| clear arc | 0.75 | 0.74 | 0.70 | 0.55 | 0.42 | 0.24 | 0.12 | 0.07 | 0.08 | 0.03 |
| blocked arc | 0.06 | 0.18 | 0.14 | 0.20 | 0.14 | 0.10 | 0.06 | 0.04 | 0.03 | 0.04 |

The arc is blocked for 0.23 of the shells (2 796 of 12 216), which hit 0.08; a clear arc passing
under 2 m hits 0.75 (n 1 771).

## Reading

No tested weight passes, under either reading of the parities.

- Charging the shot under $q$ 0.3 at the three saves asks $w \ge 0.5$ (threshold on each parity)
  or $\ge 0.25$ (all episodes only). At 0.05 and 0.07 it is charged at save_36 alone.
- Paying the mean shell of save_0 asks $w \le 0.007$, of save_2 $\le 0.079$. The two ranges do
  not meet: a factor 36 to 71 at save_0, 3 to 6 at save_2.
- The good shot stays paid at every weight.
- At the training's own start (CSV 0–20 k, side 292, hit / shell 0.108, $H$ 0.5) the bound is
  $w \le 0.069$, still under 0.25.

Limits: saves 2 and 19 hold 4 episodes, so their se is 2.3 to 4.9 times that of save_36 at equal
effect; their $q$ is the table on lagged exports; save_0 has 39 hits and 7 armed decisions at
$q \ge 0.5$. The condition on the mean shell does not rest on a se.
