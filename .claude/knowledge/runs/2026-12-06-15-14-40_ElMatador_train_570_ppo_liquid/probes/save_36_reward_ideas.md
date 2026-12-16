# Two reward redesign candidates read on 570 (2026-12-16)

Candidates of agent `idea-scout`, each replacing the whole reward, read before any choice of the
developer. $f_t$ = shells leaving the gun at decision $t$, $h_t$ = the tank's shells landing on an
enemy at $t$, $q_t$ = hit probability of a shell leaving now, $a_t$ = 1 if armed, $D_t$ = enemy
health removed by the tank since the episode began.

- « shot judged at the muzzle »: $r_t = f_t\,(2 q_t - 1)$
- « armed rent »: $r_t = a_t D_t$

Ad hoc script (3 s, no launch) on the sampled probe exports of 570 (train rules, 32 tanks) and
its training CSV. $q$ is not exported: approximated by the export's own hit / shell table by angle
of the gun line to its best enemy (0–1, 1–2, 2–3, 3–5, 5–10, 10–20, ≥ 20°) and distance (0–60,
60–100, 100–150, 150–250, > 250 m), fitted on the other parity of episodes. $D_t$ = 0.17 × the
tank's landed hits so far. Scope: recorded policies, not retrained; angles one frame late.

## 1. Sign of the mean shot under $f(2q-1)$

A calibrated $q$ gives a mean pay per shell of 2 × hit / shell − 1.

| training CSV, index (mean side) | 0–20 k (292) | 20–60 k (289) | 60–120 k (284) | 120–250 k (329) | 250–500 k (381) | 500–985 k (458) | 985–1518 k (514) | 1518–1987 k (641) |
|---|---|---|---|---|---|---|---|---|
| hit / shell | 0.108 | 0.231 | 0.310 | 0.335 | 0.349 | 0.356 | 0.366 | 0.387 |
| mean pay per shell | −0.78 | −0.54 | −0.38 | −0.33 | −0.30 | −0.29 | −0.27 | −0.23 |

| probe, side 500 | save_0 | save_2 | save_19 | save_36 (16 episodes) | 571 save_0, side 300 (cubic command) |
|---|---|---|---|---|---|
| hit / shell | 0.015 | 0.129 | 0.344 | 0.382 | 0.066 |
| shells fired in a cell where $q \ge 0.5$ | 0.00 | 0.08 | 0.29 | 0.32 | 0.02 |
| armed decisions in such a cell | 0.000 | 0.073 | 0.106 | 0.111 | 0.025 |

At save_36 the cells with $q \ge 0.5$ are: under 60 m within 10° (0.85 / 0.79 / 0.73 / 0.63 /
0.50) and at 60–100 m within 2° (0.58 / 0.55); beyond 100 m the best cell is 0.42.

## 2. Tanks without a hit

| probe, side 500 | save_0 | save_2 | save_19 | save_36 (16 episodes) | 571 save_0, side 300 (cubic command) |
|---|---|---|---|---|---|
| tanks without a hit in the episode (sd between episodes) | 0.90 (0.08) | 0.70 (0.10) | 0.30 (0.09) | 0.22 (0.08) | 0.81 (0.06) |
| living decisions before the tank's first hit ($D_t = 0$) | 0.90 | 0.71 | 0.33 | 0.23 | 0.82 |

The base reward pays those tanks no positive reward either. $D_t$ is not among the tank's inputs
(body state, health, hit direction, shells left, cooldown).

## 3. Replay on save_36, side 500, 16 episodes

Cells and credit of `replacement_reward_replay.py`: slope of the gesture's noise on the
critic-free $\lambda$-return ($\gamma$ 0.998, $\lambda$ 0.95), se robust inside a tank life.
Rule stated before the reading (the script's): retained iff turn, fine lay under 100 m and aligned
fire above +2 se and off-axis fire under −2 se. Known answer: the run's reward credits the aligned
shot (+2.8) and not the off-axis one (+0.5), as in [the batch](save_36_reward_batch.md).

| gesture (armed), all episodes / even / odd | n | run's reward | $2h - f$ | $f(2q-1)$ | $a D$ |
|---|---|---|---|---|---|
| turn toward an off-field enemy, < 100 m | 30 888 | −0.2 / −0.5 / +0.2 | −1.4 / −2.3 / +0.5 | −0.8 / −1.0 / −0.2 | +1.0 / +0.6 / +1.0 |
| the same held over 10 decisions | 30 888 | −0.5 / −0.7 / −0.0 | −1.2 / −2.6 / +1.0 | −0.9 / −1.3 / −0.0 | +1.0 / +0.4 / +1.1 |
| fine lay < 5°, < 100 m | 13 560 | +1.2 / +2.2 / −0.4 | +0.9 / +0.9 / +0.5 | −1.8 / −1.0 / −1.5 | +1.1 / +1.7 / −0.0 |
| the same held over 10 decisions | 13 560 | +1.4 / +1.9 / +0.1 | +0.8 / +0.9 / +0.4 | −1.4 / −0.4 / −1.6 | +0.8 / +1.0 / +0.2 |
| fire aligned < 2°, < 100 m | 8 110 | +2.8 / +2.1 / +1.8 | −1.4 / −0.3 / −1.7 | +1.4 / +0.6 / +1.3 | +0.2 / +0.9 / −0.7 |
| fire with the nearest ≥ 20° off | 65 574 | +0.5 / +0.2 / +0.5 | −18.5 / −12.3 / −14.1 | −18.3 / −12.3 / −13.7 | −1.4 / −1.5 / −0.5 |

On the return discounted by $\gamma$ alone, $a D$ stays within 1.6 se on every cell and
$f(2q-1)$ within 1.2 se.

## 4. Hit probability from the simulator's geometry, save_36 on true poses

Export `save_36_side500_nolag_ep16_allframes` (true poses, 16 episodes, 267 584 decisions, side
500). At every decision, the shell that would leave the gun: gun axis rebuilt from the chassis
attitude and the turret angles, low ballistic arc at 250 m/s from the pivot (ground + 4.5 m),
every living enemy continued at its velocity (chassis at ground + 2.5 m), closest approach in
metres, arc tested against the height map. $q$ = hit / shell of the real shells by predicted miss
(10 bands) and blocked path, fitted on the other parity of episodes.

- Known answers: rebuilt gun elevation equal to the exported one (p95 of the gap 0.000°); rebuilt
  bearing of the nearest enemy within 0.65° (median) of the exported yaw.
- Against the real shells: AUC of the hit 0.828 held out (angle × distance table 0.793), Brier
  0.150 (0.165), predicted against measured miss $\rho$ 0.60; calibration by band of $q$:
  0.04 → 0.05, 0.17 → 0.17, 0.42 → 0.42, 0.60 → 0.61, 0.73 → 0.73. On a clear path a predicted
  miss under 2 m hits 0.74–0.75, a blocked one 0.06–0.18.

| nearest enemy | 0–60 m | 60–100 m | 100–150 m | 150–250 m | all |
|---|---|---|---|---|---|
| hit / shell | 0.52 | 0.38 | 0.17 | 0.06 | 0.375 |
| shells fired at $q \ge 0.5$ | 0.52 | 0.39 | 0.19 | 0.06 | 0.38 |
| mean pay per shell, $2q - 1$ | −0.08 | −0.23 | −0.51 | −0.78 | −0.25 |
| armed decisions at $q \ge 0.5$ | 0.257 | 0.127 | 0.043 | 0.014 | 0.119 |

The shells fired at $q \ge 0.5$ hit 0.67 and hold 0.69 of all hits. The policy's trigger already
follows $q$: p_fire 0.06 / 0.27 / 0.53 / 0.66 / 0.76 for $q$ in 0–0.1 / 0.1–0.3 / 0.3–0.5 /
0.5–0.7 / 0.7–1; 0.63 of armed decisions are at $q < 0.1$.

Credit of the trigger's noise by level of $q$ (se inside a tank life, all / even / odd episodes):

| $q$ | n | run's reward | $f(2q-1)$ | $a D$ |
|---|---|---|---|---|
| 0–0.1 | 52 295 | −1.4 / −1.0 / −1.0 | −21.2 / −12.7 / −18.1 | −2.7 / −2.1 / −1.6 |
| 0.1–0.3 | 15 237 | −1.5 / −1.2 / −1.0 | −17.6 / −13.0 / −12.1 | −1.2 / −0.7 / −1.1 |
| 0.3–0.5 | 5 467 | +0.2 / −0.2 / +0.4 | −2.9 / −1.8 / −2.4 | −2.8 / −2.0 / −1.9 |
| 0.5–0.7 | 5 041 | +3.3 / +3.3 / +1.2 | +3.3 / +3.4 / +1.0 | +0.9 / +1.5 / −0.5 |
| 0.7–1 | 5 317 | +4.9 / +2.8 / +4.1 | +7.1 / +5.2 / +5.3 | +1.6 / +1.5 / +1.0 |

The cells of section 3 on this export, $f(2q-1)$ with this $q$: turn +0.9 / held +1.8, fine lay
+1.3 / held +0.9, fire with the nearest ≥ 20° off −20.4; $a D$: within 1 se except the off-axis
shot (−2.9 / −1.9 / −2.2). The cell « aligned < 2°, < 100 m » of section 3 is not a good shot:
its mean $q$ is 0.50 (0.34 of its unfired decisions have a blocked path), which is why
$f(2q-1)$ reads +0.4 there with this $q$ and +3.8 with the table (the table, fitted on fired
shells, overrates the unfired decisions: 0.55 against 0.45).

## 5. Learning-phase saves, side 500 (table $q$, lagged exports)

Same cells as section 3, se inside a tank life, all episodes (8 / 4 / 4 episodes).

| gesture | save_0: run / $f(2q-1)$ / $aD$ | save_2 | save_19 |
|---|---|---|---|
| turn toward an off-field enemy | +0.3 / −1.5 / +0.9 | +0.1 / +1.6 / +0.4 | +1.6 / −2.0 / +1.0 |
| fine lay < 5° | +1.2 / −0.9 / +1.2 (n 179) | +1.0 / +0.0 / +1.8 | −0.4 / +2.0 / +1.1 |
| fire aligned < 2°, < 100 m | +1.0 / −2.3 / +1.0 (n 78) | +1.5 / −0.2 / +0.3 | −0.7 / −0.6 / +0.1 |
| fire with the nearest ≥ 20° off | +1.5 / −6.6 / +1.1 | −1.5 / −2.8 / −1.3 | +1.2 / −8.5 / −0.8 |

No cell beyond 2 se replicates on both parities except the off-axis shot under $f(2q-1)$ at
saves 0 and 19.

## Reading

Neither candidate meets the rule: neither credits the turn or the fine lay, at any save.

$f(2q-1)$ does what it states on the trigger and nothing else: it charges the shots below
$q$ 0.3 (−21 / −18 se) that the run's reward leaves free (−1.4 / −1.5 se), and pays the shots
above 0.5 as the run's reward already does. The better $q$ leaves the economy as the table gave
it: mean shell −0.25 at save_36, 0.38 of the shells and 0.12 of the armed decisions at
$q \ge 0.5$. Its breaking point stays the start: mean shell paid under 0 at every index of the
training, at most 2 × hit / shell of paying shells for an untrained policy (0.03 at side 500,
0.13 at side 300) — the configuration of runs 465 and 487, whose trigger went out.

$a D$ credits no gesture beyond 2 se replicated, the trigger included (bad shots −2.7 se, good
shots +1.6 se at most), and is 0 for 0.81–0.90 of the tanks of an untrained policy.
