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

## Reading

Neither candidate meets the rule. $f(2q-1)$ charges the off-axis shot and nothing else: the
aligned shot is not paid beyond 2 se, and the mean shell is paid under 0 at every index of the
training, with no cell at $q \ge 0.5$ for an untrained policy (0.000–0.025 of armed decisions) —
the configuration of runs 465 and 487, whose trigger went out. $a D$ credits no gesture on the
recorded policy, the trigger included, and is 0 for 0.81–0.90 of the tanks of an untrained policy.
