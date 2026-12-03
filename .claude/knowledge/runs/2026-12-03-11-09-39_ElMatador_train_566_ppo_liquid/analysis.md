# train_566_ppo_liquid — analysis at 52 k (running)

## Header

- Agent `ppo_liquid`, ElMatador, launched 2026-12-03 11:09, last row 13:18 (2.15 h), index 52 142,
  24 k steps/h (775 k tank-steps/h), running.
- Effective commit `5b481cf0` (feat(agent): learning-progress spawn curriculum), clean tree at
  launch, no commit after — confidence high.

## What this run tests

Single change vs 565: spawn curriculum `ProgressCurriculum` (bound $u$, kill-ratio rule, start
at side 250) replaced by `LearningProgressCurriculum` (plan 2026-12-03): $K = 6$ bins of 194 m over
250–1414, $p_b = 0.8\,\text{ALP}_b/\sum \text{ALP} + 0.2/6$, ALP = |least-squares slope of
per-episode hit/shell over the bin's last 32 episodes|; **uniform $p_b = 1/6$ until every bin holds
32 episodes**. Config otherwise ≡ 565 (game shell rule, spaced spawn, `gae_lambda` 0.95).

## CSV reading

- `p_bin_0..5` = 0.167 on every row ⟹ still in bootstrap at 52 k. Episodes ≈ 52 142 / 210
  decisions ≈ 248 ⟹ ≈ 41 per bin on average; bootstrap exit expected within the next ≈ 10–20 k.
- Sides drawn uniform over 250–1414 (CSV `side` mean 713 at 40–55 k vs 250 for 564 / 565).
- Equal index 40–55 k (565 / 564 at side 250):

| | 566 | 565 | 564 |
|---|---|---|---|
| hit | 0.013 | 0.246 | **0.248** |
| kill / ep | 0.036 | 7.42 | **7.75** |
| miss (m) | 87.3 | **17.5** | 18.8 |
| fire | 0.49 | 0.82 | **0.84** |
| dry | 0.87 | **0.78** | **0.78** |
| ev | 0.57 | **0.85** | 0.84 |
| Hc | −0.019 | **0.046** | 0.034 |

- Within 566 0–52 k: hit 0.006 → 0.018 (16-episode window, noisy, sd ≈ 0.005), kills ≈ 0 (four
  single-episode blips), miss flat 85–90 m, Hd 0.691 flat (trigger untrained), Hc 0.12 → −0.03
  smooth, α decaying from 1e-3 (4.5e-4, not floored), kl 0.003 → 0.0095, skip 0. No break besides
  these monotone drifts.

## Diagnosis

- **Established (code-imposed)**: the bootstrap spends ≈ 250 episodes (≈ 55–65 k) uniform over
  250–1414; 5/6 of them at sides ≥ 444 where 565 s15 — a trained agent — hit 0.20 (707), 0.047
  (1000), 0.012 (1414). The untrained agent gets almost no hit signal there (s0 random floor
  0.16–0.23 %). 565 at the same index had already learned the side-250 skill (hit 0.25).
- **Established**: no learning visible yet on the train metrics (miss flat, Hd flat, kills ≈ 0);
  hit ≈ ×3–5 the random floor only.
- **Undecided**: what ALP does after bootstrap. Far bins have $x_e \approx 0$ with tiny variance,
  bin 0 has the only real slope ⟹ prediction: $p_0$ dominant (up to 0.83). Risk: if bin 0's slope
  over its 32 episodes is not resolved above the noise of the others, $p$ stays near uniform and
  the run keeps starving.

## Options (no decision)

1. Let it run, watch the bootstrap exit. Marker: first row with `p_bin_*` ≠ 0.167 (≈ 55–70 k);
   prediction if the teacher works: `p_bin_0` (and later `p_bin_1`) ≥ 0.4 within 10 k of exit, hit
   rising toward the 565 trajectory at side ≤ 444. If $p$ stays within 0.1–0.25 over 20 k after
   exit ⟹ ALP not resolving, starvation persists.
2. Bootstrap cost is structural (uniform start validated, P4). Any change (start on bin 0, shorter
   bootstrap) is a formulation change ⟹ G3; evaluator = this same `p_bin` / hit marker.
3. Probe at a save after the exit (sides 300 / 707 / 1000) to compare with 565 s15's profile —
   launch gated (G7).
