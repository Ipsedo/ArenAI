# train_586 save_6 — probe, sides 290 and 425, against 584 save_6

| | |
|---|---|
| saves | 586 save_6 and 584 save_6, index ≈ 162 k |
| binary | `build/` probe built from the `2b43e645` tree; model, core and agent code identical to 584's `4254bcf3` (probe/match diffs are instrument additions): `--force` for both |
| settings | sides 290 and 425, 4 episodes each, stochastic, CUDA, GPU shared with the training of 586 |

| | 586 290 | 584 290 | se | 586 425 | 584 425 | se |
|---|---|---|---|---|---|---|
| hit / shell | **0.319** | 0.288 | +1.7 | 0.225 | **0.247** | −0.8 |
| armed p_fire aligned < 5° & < 40 m | 0.81 | **0.91** | −4.2 | 0.80 | **0.90** | −1.8 |
| armed p_fire off axis ≥ 20° | **0.48** | 0.67 | −3.9 | **0.45** | 0.53 | −1.4 |
| shells fired per tank by 3 s | **10.2** | 10.9 | −2.0 | **9.9** | 10.3 | −1.0 |
| emptied by 10 s | **0.38** | 0.70 | −4.5 | **0.73** | 0.84 | −1.9 |
| episode length s | 26.3 | 9.8 | +5.9 | 22.6 | 9.3 | +8.1 |
| median canon σ x | 0.37 | 0.047 | — | 0.37 | 0.082 | — |

## Reading

- Same picture as save_5: hit/shell within noise of 584, off-axis trigger lower at 290, aligned
  trigger lower too, opening salvo slightly smaller at 290 (−2.0 se).
- Reserve shares stay confounded by the 3× longer episodes and the 3-shell refill.
- Canon σ still ~5–8× 584's.
