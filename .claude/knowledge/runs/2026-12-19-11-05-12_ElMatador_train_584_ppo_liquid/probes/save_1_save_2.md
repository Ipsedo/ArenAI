# 584 save_1 (index 27k) — probe, side 290, 4 episodes, stochastic

2026-12-19, binary `856926bf` (no inference diff with run code `4254bcf3`), GPU shared with run 584
training. Reference: 580 save_1, same side and settings.

| side 290 | 584 s1 | 580 s1 |
|---|---|---|
| tank-episodes emptied | 0.914 | 0.906 |
| first empty p50 (s) | 2.9 | 2.9 |
| disarmed fraction | 0.569 | 0.517 |
| shots/s per tank | 1.49 | 1.65 |
| hit/shell | 0.225 | 0.265 |
| trigger ratio aligned/off | 1.15 | 1.07 |

The dump is unchanged at 27k: 584 equals 580 at equal index. Expected: the peek curriculum has
only bin 1 (p 0.2) open so far; side 290 plays the same as in 580. CSV agrees: `dry` 0.61 ± 0.03
vs 0.63 ± 0.06 over 30–40k.

## save_2 (54k), same side and settings, 2026-12-19 14:40

| side 290 | 584 s2 | 584 s1 |
|---|---|---|
| tank-episodes emptied | 0.852 | 0.914 |
| first empty p50 (s) | 3.0 | 2.9 |
| shots/s per tank | 1.97 | 1.49 |
| hit/shell | 0.266 | 0.225 |
| trigger ratio aligned/off | 1.29 | 1.15 |

Emptied −0.06 = 1.5 se (binomial on 128 tank-episodes each, clustering ignored): within noise.
First empty unchanged, shots per second +32 %. The dump does not recede from s1 to s2. CSV
60–80k: `dry` 0.56 ± 0.05 vs 580 0.63 ± 0.11 at equal index, mean side 382 vs 283 m (bin 1 opened,
bin 2 peeked at 0.16).
