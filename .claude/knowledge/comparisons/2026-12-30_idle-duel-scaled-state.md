# Idle duel with images: the state vector raw against scaled

2026-12-30, `outputs/idle_duel_014_ppo_liquid` (raw vector) and `015` (`--scaled_state`, the one difference), seed 1, 100 k
index, `--shell_discount 0.9 --gamma 0.99`, guns born uniformly over the circle, one binary (`6178cac7`). Reference beside them:
`idle_duel_011`–`013`, the angle given as numbers and no image, seeds 1, 2, 3.

## Verdict

**Neither version passes 0.80. By the rule written before the launch the reading is undecided: 015 gains 0.093 hit per
shell from save_8 to save_10 (row « up by ≥ 0.06 »), 014 gains 0.044. The scaling's effect is within noise on one seed.**

## Reading

`--shooter saved`, deterministic, 128 duels per save (4 × 32, seeds 9101–9104), `--min_offset_deg 30`; ± is the standard error
over duels. Raw data: `outputs/idle_duel_bench_2026-12-30/`.

| hit per shell / killed | save_8 | save_9 | save_10 |
|---|---|---|---|
| 014, images, raw | 0.66 ± 0.03 / 0.73 ± 0.04 | 0.70 ± 0.03 / 0.70 ± 0.04 | 0.70 ± 0.03 / 0.65 ± 0.04 |
| 015, images, scaled | 0.62 ± 0.03 / 0.66 ± 0.04 | 0.71 ± 0.03 / 0.74 ± 0.04 | 0.71 ± 0.03 / 0.77 ± 0.04 |
| 011, angle as numbers | 0.90 / 0.94 | 0.92 / 0.96 | 0.93 / 0.95 |
| 012, angle as numbers | 0.85 / 0.91 | 0.90 / 0.91 | 0.86 / 0.90 |
| 013, angle as numbers | 0.94 / 0.94 | 0.88 / 0.91 | 0.86 / 0.94 |

- 015 less 014: hit per shell −0.04, +0.01, +0.01 (± 0.04); killed −0.07, +0.04, +0.12 (± 0.06).
- The gain of 015 is 2.1 standard errors and all of it lies between save_8 and save_9; save_9 to save_10 is flat for both.
- 011–013 pass on save_9 and save_10, 3 seeds of 3, under the births of 014 and 015.

In training, sampled play, births at any angle, by tenth of the 100 k index:

| hit per shell | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 014 | 0.07 | 0.24 | 0.32 | 0.34 | 0.38 | 0.41 | 0.46 | 0.53 | 0.57 | 0.62 |
| 015 | 0.06 | 0.19 | 0.27 | 0.31 | 0.37 | 0.38 | 0.47 | 0.54 | 0.60 | 0.63 |

## What the misses are

save_9 and save_10 together, 256 duels per run; the angle is from the gun to the launch that hits.

| | 014 | 015 | 011–013 |
|---|---|---|---|
| shells missed, fired over 18° off | 0.15 | 0.13 | 0.002–0.009 |
| shells missed, fired 3–18° off | 0.12 | 0.13 | 0.04–0.08 |
| shells missed, fired under 3° off | 0.03 | 0.03 | 0.03–0.06 |
| duels ended with the target alive and shells left | 45 | 23 | 1 / 11 / 4 |

With images, about half of the missed shells leave over 18° off, where the numeric-angle runs almost never fire. What makes the
image runs fire there (the image does not hand over the angle, or the trigger does not wait yet) is not separated.

## Limits

- One seed per version: the spread between seeds with images is not measured.
- 014 and 015 against 011–013 differ by the images and by the angle given: this does not single out the vision encoder.

`ev=6178cac7 on=observation,network,loss,reward`
