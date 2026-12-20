# train_586 save_4 — probe, side 290

| | |
|---|---|
| run | train_586_ppo_liquid (584 with `shells_per_hit` 3 instead of 2, single variable) |
| save | save_4, index 108 k, spawn bins open 0–1 (CSV `p_bin_2` 0) |
| binary | `build/arenai_agent/arenai_agent_probe`, built 2026-12-20 09:28:57 from the tree that was committed as `2b43e645` at 09:40 (sources last modified 09:28:10): run code, launched with `--force` |
| settings | side 290, 4 episodes, stochastic, CUDA, GPU shared with the training of 586 |
| reference | 584 save_4 side 290, same binary family, 4 episodes |

Decision rule written before the run: 3 refunded shells help if emptied < 0.71 **and** hit/shell ≥ 0.30.

| | 586 s4 | 584 s4 | (586 − 584) / se |
|---|---|---|---|
| shells fired per tank by 3 s | 10.7 | 11.1 | −0.9 |
| tank-episodes that empty | 0.82 | 0.71 | +3.9 |
| emptied by 10 s | 0.59 | 0.70 | −3.7 |
| hit / shell | 0.265 | 0.298 | −2.4 |
| armed p_fire aligned < 5° & < 40 m | 0.80 | 0.90 | −6.6 |
| armed p_fire off axis ≥ 20° | 0.63 | 0.63 | 0.0 |
| median canon σ x / y | 0.28 / 0.25 | 0.035 / 0.032 | — |
| episode length s | 22.7 | 8.8 | +4.0 |

## Reading

- Rule: refuted on both terms at save_4 (emptied 0.82, hit/shell 0.265).
- Opening dump unchanged: same shells by 3 s, first empty reserve 4.3 vs 4.5 s.
- The emptied share is confounded by episode length (the all-dry end comes later when a hit
  refunds 3): 586 empties less by 10 s, more by 30 s. Not read as restraint or its absence.
- Trigger less selective: aligned p_fire 0.80 vs 0.90, off axis equal.
- Canon σ is ~8× 584's at equal index; aim noise is a candidate for the lower hit/shell, not tested.

## Next

- save_5 (135 k) at sides 290 and 425, as 584 s5.
