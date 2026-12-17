# train_578_ppo_liquid save_2 — probe (2026-12-17)

| | |
|---|---|
| index | 54 k (save_every 27 000), bin 0 only open |
| binary | `build/arenai_agent/arenai_agent_probe`, built 2026-12-16 22:33 from the tree later committed as `cd08405e` (source mtime 22:33:16 < build 22:33:23, unchanged since) ⟹ run's code; launched with `--force` over the dating diff on `environment.cpp` |
| sides / episodes / mode | 500 and 1000, 4 episodes each, stochastic, 32 tanks, economy 10 / 2 / 30 from `config.json` |
| GPU | shared with the training of 578 |
| reference | 570 save_2 side 500 (54 k, binary `66b53bac`). 570 → 578 differ by 76 code files (real-trajectory aim potential c = 1, engine, convex items, panorama camera…) ⟹ **confounded**; asked by the developer anyway |

## Summary

| side 500 | 578 s2 | 570 s2 | (578 − 570) / se |
|---|---|---|---|
| hit / shell (episode sd) | 0.070 ± 0.031 | **0.128 ± 0.021** | −3.1 |
| shots < 5° | 0.309 | **0.432** | −2.6 |
| shots ≥ 20° off axis | 0.276 | **0.210** | +2.8 |
| turret < 5° (armed and not) | 0.281 | **0.414** | — |
| armed < 5° with best target 0–60 m | 0.398 (sd 0.24) | **0.796** (sd 0.07) | — |
| first empty reserve, median s | 2.8 | 2.9 | −1.0 |
| shells per tank by 10 s | 11.1 | 12.8 | −2.8 |
| trigger ratio (n aligned & close) | 1.13 (17) | 1.21 (13) | noise |
| σ canon_x p50 | 0.31 | 0.27 | — |

Side 1000: hit / shell 0.0008, 0.67 of shots at a best target beyond 250 m, armed < 5° 0.10–0.28 by distance, every
tank-episode empties by 2.7 s (median); no 570 s2 reference at this side.

## Reading

- Aim: 578 s2 aims less than 570 s2 at equal index, beyond noise on hit / shell and on the share of aligned shots,
  most at 0–60 m (armed within 5° 0.40 vs 0.80). Agrees with the CSV lag (hit 0.210 vs 0.251 at 43–58 k).
- Reserve: the opening dump is the same (every tank empties, median 2.8 s); 578 fires fewer shells per tank only
  because it hits less (fewer refills, `shells_per_hit` 2).
- Trigger: no selectivity in either (ratio near 1, n < 20 aligned & close).
- The decor symptom is not readable here: 578 carries 570's decor.
- Turret shares of 570 s2 come from a binary with the one-frame `get_model_matrix()` lag (if not since corrected);
  hit / shell and miss are on true poses in both.

## Conclusions

Established (single save, 4 episodes, confounded): at 54 k, 578 is behind 570 on aim and hit and equal on the
reserve dump; none of the four game symptoms (hits only close, swinging gun, no flank turn, reserve on the decor)
is reduced at this save. Not attributable to the aim potential: 76 files differ.
