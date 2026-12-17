# train_580_ppo_liquid — analysis at 18 k (running)

- Agent ppo_liquid, launched 2026-12-17 10:49, last row 11:38, index 18 k, 22.2 k steps/h
  (579: 24.7 k, −10 %), 32 tanks.
- Effective commit `66e9a1a0` (high confidence: launched 1 min after it, clean tree, config
  identical to 579).

## What this run tests

579 + `66e9a1a0`, single variable: the training episode ends when no shell in flight can still
reach a tank (drag-free ballistic path vs the disc each living tank covers at top speed), instead
of waiting for every shell in flight up to its 20 s life.

Structurally changed by the cut, not comparable to 579: `ep`, and every per-decision column
(`r_*`, `fire`, `dry`), since the removed tail decisions were dry, shot-less ones.
Comparable: per-episode `hit`, `kill`, and `miss`.

## CSV reading (6 k windows, spawn bin 0 throughout, all runs)

| index window (k) | 0–6 | 6–12 | 12–18 |
|---|---|---|---|
| ep 579 (s) | 24.5 | 24.5 | 24.4 |
| ep 580 (s) | 6.7 | 10.7 | 11.6 |
| hit 570 | 0.047 | 0.092 | **0.165** |
| hit 578 | 0.050 | 0.070 | 0.097 |
| hit 579 | 0.047 | 0.062 | 0.089 |
| hit 580 | **0.052** | **0.111** | 0.154 ± 0.016 |
| kill/ep 570 | 0.03 | 0.94 | **3.49** |
| kill/ep 578 | 0.13 | 0.33 | 0.62 |
| kill/ep 579 | 0.03 | 0.41 | 0.70 ± 0.10 |
| kill/ep 580 | **0.15** | **1.33** | 2.69 ± 0.72 |
| miss 579 (m) | 25.8 | 26.7 | 26.1 |
| miss 580 (m) | 26.1 | 24.6 | **21.8** |

Learning side: ev 0.80 (579: 0.79), kl 0.0098 (579: 0.0077), clip 0.158 (579: 0.124), skip 0.
Hc −0.066 ± 0.019 at 12–18 k (579: −0.007 ± 0.024), still falling (−0.087 at the last row);
every α decreasing from its initial 1e-3 (7.6e-4 at 18 k).

## Diagnosis

- Established (beyond window sd): at 12–18 k, 580 is ahead of 579 on hit (0.154 vs 0.089) and
  kill/ep (2.69 vs 0.70), and its miss distance drops (21.8 vs 26.1 m). Same number of decisions
  per index, about twice as many episodes (ep 11.6 vs 24.4 s): the decisions removed were the
  wait for lost shells.
- Within noise: 580 vs 570 on hit and kill/ep at 12–18 k (0.154 vs 0.165; 2.69 vs 3.49, sd
  0.72). 580 is back at 570's early pace, not beyond it.
- Undecided: whether 580 holds past bin 1 opening (579 broke there, 110 k); whether the faster
  fall of Hc is the cut's effect (more fighting decisions per update) or a σ collapse to come.
- Not covered by the CSV: trigger selectivity, emptied reserve; and only the game judges.

## Markers

- Hc: below −0.2 with α still above its floor ⟹ σ shrinking faster than the target.
- hit / kill/ep at 45–60 k against 570 (0.249 / 7.69) and 579 (0.209 / 4.90).
- Bin 1 opening index (579: 110 k) and hit on bin-0 episodes after it.
- `dry` (0.59–0.65) counts living tanks with an empty reserve while others are still armed; the
  cut does not touch that part.
