# Idle duel with images, trained with a lasting turret noise: it does not learn to aim

2026-12-31, `idle_duel_017` (100 k index, 24 907 s): `idle_duel_016` with `--noise_persistence "[0,0,0.82,0]"`, the one difference; same
seed, one run each. Rule written before the run (`25c7efe1`), applied as written. Raw data: `outputs/idle_duel_bench_017_2026-12-31/`.

## Verdict

**The lasting left-right noise makes the run worse: 0.16 hit per shell at save_10 against 0.71 for `016`. By the first line of the rule it did
not learn to aim, and nothing is said on the turn. The missed shells are fired before the gun arrives: 81 % leave with the gun over
18° off the target (`016`: 19 %).**

## The rule

| in this order | read | |
|---|---|---|
| under 0.40 hit per shell at save_10: did not learn to aim, nothing is said on the turn | 0.16 | **yes** |
| right side ≥ 0.80 / 0.60–0.80 / ≤ 0.60 | 0.52 ± 0.05, not judged | — |

The credit reading at save_2 and save_5 belongs to the last line, which is not reached: not run.

## Played duels

Deterministic, born 30° or more off, drawn sites, 128 duels per save.

| | 016 save_9 | 016 save_10 | 017 save_9 | 017 save_10 |
|---|---|---|---|---|
| hit per shell | 0.67 | 0.71 | 0.20 | 0.16 |
| killed | 0.66 | 0.75 | 0.20 | 0.16 |
| killed, born 90–170° off | 0.52 | 0.67 | 0.00 | 0.00 |
| ended out of shells | 0.22 | 0.19 | 0.80 | 0.84 |
| gun ever within 5° of the target | 0.73 | 0.85 | 0.23 | 0.20 |
| shells fired with the gun over 18° off | 0.25 | 0.19 | 0.76 | 0.81 |
| hit per shell, gun within 5° | 0.96 | 0.96 | 0.90 | 0.99 |
| mean size of the left-right command | 0.25 | 0.39 | 0.13 | 0.13 |

Within 5° it hits as `016` does. It turns the turret little and empties its reserve in 21 decisions (`016`: 50).

## In training

Sampled play, births at any angle, by tenth of the run.

| | 0–10 k | 20–30 k | 40–50 k | 60–70 k | 90–100 k |
|---|---|---|---|---|---|
| hit per shell, 016 | 0.04 | 0.25 | 0.33 | 0.40 | 0.62 |
| hit per shell, 017 | 0.02 | 0.18 | 0.20 | 0.22 | 0.22 |
| updates cut by the early stop (`skip`), 016 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 |
| updates cut by the early stop (`skip`), 017 | 0.00 | 0.08 | 0.24 | 0.31 | 0.46 |
| `alpha_canon_x`, 016 | 0.0009 | 0.0008 | 0.0007 | 0.0007 | 0.0007 |
| `alpha_canon_x`, 017 | 0.0009 | 0.0009 | 0.0012 | 0.0015 | 0.0020 |

## When the gap opens

Same bench (deterministic, 128 duels per case), read after the rule, 2027-01-01. Raw data: `outputs/idle_duel_bench_early_2027-01-01/`.

| hit per shell | save_2 | save_5 | save_10 |
|---|---|---|---|
| 016 | 0.11 ± 0.03 | 0.28 ± 0.03 | 0.71 ± 0.03 |
| 017 | 0.11 ± 0.03 | 0.10 ± 0.02 | 0.16 ± 0.03 |
| gap | 0.00 ± 0.04 | +0.19 ± 0.04 | +0.55 ± 0.04 |
| 016 / 017, born 30–90° off | 0.23 / 0.22 | 0.48 / 0.20 | — |

At 20 k index both aim alike: the lower hits of `017` in sampled play before that are the noise shaking the gun as it plays, not a worse
policy. From 20 k on, as the early stop sets in (0.08 of the updates over 20–30 k, 0.24 over 40–50 k), `017` stops progressing.

## Not established

Two causes fit, and this run does not separate them; the timing points to the first:

- the early stop: on the turret's conditional law the KL of a one-decision shift counts ×5, so the updates are cut and learning stalls;
- the noise itself, once the agent has started to aim: `alpha_canon_x` doubles, alone of the axes, the left-right noise sits
  under its entropy target. Its σ was not read.

## Limits

- One seed; the spread between seeds with images was never measured.
- Credit measured on the frozen `016` (`2026-12-31_idle-duel-held-noise.md`) did not foretell what the training did with it.

`ev=9770bb8d on=noise,loss,observation`
