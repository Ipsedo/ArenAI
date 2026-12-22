# 589 save_3 — the joint training's early-stop probe, 10 shells for all

2026-12-22 18:12–18:16, `probe_checkpoint.py --initial_shells 10 --force`, binary `8372b4cf` (`build/`, built
11:55). Inference diff with the run's `e22cc523`: the probe's `--min_initial_shells` / `--max_initial_shells`
defaults only, both passed explicitly: no effect. GPU shared with run 589's training (index ≈ 125 k), ≈ 2 min per cell.

Protocol: save_3 (81 k), `--spawn built` (the game's spawn, gun north), 32 tanks, 32 episodes per cell, stochastic,
10 shells for every tank, 2 per hit, cap 30, sides 550 and 1000. Exports `save_3_side{550,1000}_sh10.*`.

Rule set before the training (`docs/decisions.md`, joint-training row of 2026-12-22): stop early iff armed p_fire is
above 0.5 at 20° or more off.

**Verdict: the early-stop condition is met at both sides.**

Armed = can fire with shells left, every step (the reading of run 588's `run.md` fact of 2026-12-22 10:49); angle off
the nearest target; 588 save_3 from `probes/save_3_side{550,1000}_built_32ep.csv` (binary `869578f9`, 10 shells).

| armed p_fire ↓ off target | < 2° | 2–5° | 5–10° | 10–20° | 20–45° | 45–90° | > 90° | n |
|---|---|---|---|---|---|---|---|---|
| 589 s3, side 550 | 0.714 | 0.719 | 0.710 | 0.674 | **0.653** | **0.685** | **0.684** | 15 398 |
| 588 s3, side 550 | 0.844 | 0.813 | 0.779 | 0.760 | 0.774 | 0.768 | 0.767 | 18 183 |
| 589 s3, side 1000 | 0.708 | 0.720 | 0.710 | 0.659 | **0.650** | **0.679** | **0.669** | 14 899 |
| 588 s3, side 1000 | 0.801 | 0.776 | 0.758 | 0.752 | 0.752 | 0.773 | 0.771 | 14 093 |

| 20° or more off, mean ± sd over 32 episodes | side 550 | side 1000 |
|---|---|---|
| 589 s3 armed p_fire ↓ | **0.670 ± 0.014** (n 5 040) | **0.664 ± 0.021** (n 5 169) |
| 588 s3 armed p_fire ↓ | 0.770 ± 0.018 (n 3 922) | 0.764 ± 0.015 (n 3 649) |
| 589 s3 share of these decisions above 0.5 ↓ | **0.941** | **0.930** |
| 588 s3 share of these decisions above 0.5 ↓ | 1.000 | 1.000 |

Reserve and shooting, 589 s3 (`reserve_reading.py`, mean ± sd over episodes), sides 550 / 1000:

| | side 550 | side 1000 |
|---|---|---|
| shells fired per tank by 1 s / 2 s / 3 s | 3.94 / 7.51 / 8.83 | 4.00 / 7.58 / 8.75 |
| tank-episodes that empty by 3 s | 0.929 ± 0.044 | 0.947 ± 0.034 |
| first empty reserve, median s | 2.33 ± 0.06 | 2.31 ± 0.07 |
| episode length s (ends when all are dry) | 4.3 ± 1.3 | 3.9 ± 0.8 |
| hit per shell | 0.018 ± 0.016 | 0.003 ± 0.004 |
| shots fired within 5° / 20° or more off | 0.35 / 0.26 | 0.34 / 0.29 |
| decisions with the turret within 5° of a target | 0.238 | 0.245 |
| armed p_fire: all armed mean, minimum, Spearman with the angle | 0.693, 0.246, −0.21 | 0.686, 0.240, −0.24 |

Reading:

- Established: at 81 k the trigger born at 0.1 stands at 0.65–0.72 at every angle, 0.67 / 0.66 at 20° or more off,
  above 0.5 on 0.94 / 0.93 of those decisions; the reserve of 10 is emptied in 2.3 s (median), by 3 s for 0.93 /
  0.95 of tank-episodes. The CSV's derived mean of 0.71 at 75–90 k (`analysis.md`) is confirmed (0.69).
- Against 588 save_3, same reading: 0.10 lower at 20° or more off at both sides (about 20 se of the difference over
  episodes), and a tail under 0.5 that 588 does not have (0.06–0.07 of the off-target decisions, minimum 0.25). One
  seed, two levers confounded, two probe binaries: attributed to neither.
- Not read: `aligned < 5° and < 40 m` (n 0 at both sides); the game (match at save_5).
