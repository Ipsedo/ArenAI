# train_586 save_5 — probe, sides 290 and 425

| | |
|---|---|
| run | train_586_ppo_liquid (584 with `shells_per_hit` 3 instead of 2) |
| save | save_5, index 135 k, CSV `p_bin_2` 0.2 at the save |
| binary | same as save_4 (`build/`, built from the `2b43e645` tree, `--force`) |
| settings | sides 290 and 425, 4 episodes each, stochastic, CUDA, GPU shared with the training of 586 |
| reference | 584 save_5, same sides and episodes |

| | 586 s5 290 | 584 s5 290 | se | 586 s5 425 | 584 s5 425 | se |
|---|---|---|---|---|---|---|
| hit / shell | 0.296 | 0.295 | 0.0 | 0.233 | 0.231 | +0.1 |
| armed p_fire aligned < 5° & < 40 m | 0.80 | 0.90 | −4.6 | 0.88 | 0.90 | −0.8 |
| armed p_fire off axis ≥ 20° | 0.50 | 0.69 | −3.9 | 0.43 | 0.56 | −2.1 |
| ratio aligned / off axis | 1.61 | 1.33 | — | 2.02 | 1.57 | — |
| shells fired per tank by 3 s | 10.5 | 10.8 | −0.7 | 9.3 | 10.3 | −2.3 |
| emptied by 3 s | 0.10 | 0.23 | −2.2 | 0.23 | 0.41 | −4.6 |
| emptied by 10 s | 0.45 | 0.74 | −4.3 | 0.72 | 0.90 | −5.2 |
| tank-episodes that empty | 0.72 | 0.75 | −0.7 | 0.87 | 0.91 | −1.5 |
| episode length s | 33.3 | 10.0 | +3.4 | 26.7 | 10.2 | +5.0 |
| median canon σ x | 0.29 | 0.039 | — | 0.35 | 0.051 | — |

## Reading

- hit/shell equal to 584 at both sides: the s4 gap (0.265 vs 0.298) closed.
- Off-axis trigger lower at both sides (0.50 / 0.43 vs 0.69 / 0.56), aligned equal at 425 and
  lower at 290: more selective than 584 at equal index, the only trigger difference beyond noise.
- Reserve: emptied later at both sides, but shells fired by 3 s are unchanged at 290 (refill from
  3-shell hits delays the empty reserve, not restraint) and slightly fewer at 425 (−2.3 se).
  Episode length (all-dry end) is 3× longer: whole-episode shares are not comparable.
- Canon σ stays ~7× 584's.

## Next

- Game match of 586 s5 against 584 s5 under game rules: the only verdict on whether 3 shells helps.
