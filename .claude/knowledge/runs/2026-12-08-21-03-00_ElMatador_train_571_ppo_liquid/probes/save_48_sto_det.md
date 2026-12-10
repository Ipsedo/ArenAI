# 571 save_48 (1297 k) — time to the first empty reserve, sampled vs deterministic actions

Question (developer, 2026-12-10): « en combien de temps sa réserve se vide en stochastique et en
déterministe ? ». Launch authorised (G7, « 4 sondes save_48 »), 2026-12-10 07:42–08:10 (≈ 7 min
per probe, GPU shared with training 571; a first launch at 07:41 aborted on a CLI error —
`arenai_agent_probe` takes no positional agent name — and measured nothing). Binary: throw-away
build B at `b38d906d` (see `save_19_truegeom.md`), scratchpad run view (`config.json` missing from
the run folder), shell economy 10 / +2 per hit / max 30. Train rules, 32 tanks, 8 episodes per
probe (256 tank-episodes), sides 500 and 1000; the only variable between the two columns is
`--deterministic`. Exports: `outputs/train_571_ppo_liquid/probes/save_48_side{500,1000}_{sto,det}.csv`.

First empty reserve = first decision with `shells <= 0` (step × 0.1 s), per tank-episode; a tank
killed before emptying counts as not emptied. ± = sd over the 8 episodes.

| probe, save_48 | side 500 sampled | side 500 deterministic | side 1000 sampled | side 1000 deterministic |
|---|---|---|---|---|
| tank-episodes that empty | 0.60 ± 0.09 | **0.53 ± 0.07** | 0.90 ± 0.05 | **0.72 ± 0.10** |
| first empty, median (p10 – p90), s | 10.8 (3.5 – 46.9) | 10.4 (4.2 – 66.0) | 12.8 (4.2 – 42.0) | **16.1** (4.1 – 90.8) |
| per-episode median, s | 10.5 ± 2.3 | **12.3** ± 5.0 | 12.9 ± 1.7 | **16.3** ± 4.8 |
| emptied by 10 s | 0.28 ± 0.09 | **0.25** ± 0.07 | 0.36 ± 0.04 | **0.28** ± 0.09 |
| emptied by 30 s | 0.50 ± 0.09 | **0.41** ± 0.09 | 0.75 ± 0.09 | **0.50 ± 0.12** |
| emptied by 60 s | 0.55 | **0.46** | 0.86 | **0.58** |
| episode length, mean (s) | 151 | 180 (time limit, 8/8) | 98 | 180 (time limit, 8/8) |

- Side 500: the two modes empty at the same pace (median 10.8 vs 10.4 s; share emptied 0.60 vs
  0.53, one sd).
- Side 1000: sampling empties more tanks — 0.90 vs 0.72 and 0.75 vs 0.50 by 30 s, beyond both
  sds; the median delay 12.8 vs 16.1 s is within the deterministic episode sd (4.8 s).
- Fast tail equal in every cell: the first 10 % are dry in 3.5–4.2 s.
- Every deterministic episode reaches the 180 s limit; sampled episodes end earlier (5/8 at side
  500 reach it, 1/8 at side 1000).

Same definition on the game matches (deterministic, game rules, 16 tanks + idle player, 128
tank-matches; side 1000 / side 500):

| match | emptied | first empty, median (p10 – p90), s | emptied by 10 s / 30 s |
|---|---|---|---|
| 571 s48 | 0.78 / 0.70 | 25.2 (5.0 – 122) / 13.4 (3.9 – 96) | 0.23 / 0.41, 0.27 / 0.52 |
| 571 s32 | 0.73 / 0.65 | 9.6 (3.2 – 73) / 9.6 (4.0 – 50) | 0.38 / 0.52, 0.36 / 0.55 |
| 570 s36 | 0.70 / 0.69 | 26.9 (7.3 – 135) / 17.6 (5.6 – 130) | 0.12 / 0.38, 0.19 / 0.42 |

Sampled probe of save_32 (true-geometry export, same definition): 0.92 / 0.61 emptied, median
8.7 / 8.2 s. Match vs probe differ by tank count, player and rules: not a sampled-vs-deterministic
comparison.
