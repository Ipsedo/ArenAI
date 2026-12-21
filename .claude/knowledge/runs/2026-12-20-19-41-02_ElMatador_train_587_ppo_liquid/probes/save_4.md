# train_587_ppo_liquid — save_4 probe (side 290)

| | |
|---|---|
| run / save | train_587_ppo_liquid save_4, index 108 k, frontier bin 2 |
| binary | `build/arenai_agent/arenai_agent_probe`, built 2026-12-20 19:36 at `0df853d6` |
| compatibility | run code `a3156bc3`; diff run → binary on `probe/panorama_gradients.cpp`, `probe/sigma_gradients.cpp` only (the λ split's call sites in two probe tools), no inference effect ⟹ `--force` |
| mode | side 290, 4 episodes, stochastic, economy 10 / 2 per hit / cap 30, `--cuda`, GPU shared with run 587's training; probed 2026-12-21 00:54 |

## Decision rule (`docs/decisions.md` row 2026-12-20, critic λ 0.995)

| quantity, side 290 | 587 s4 | 584 s4 | 586 s4 | rule (carried) | met |
|---|---|---|---|---|---|
| armed off-axis p_fire (≥ 20°) | 0.683 ± 0.122 | 0.630 ± 0.112 | 0.628 ± 0.033 | ≤ 0.50 | no |
| shells fired per tank by 3 s | 10.77 ± 0.31 | 11.10 ± 0.73 | 10.73 ± 0.42 | ≤ 9 | no |
| armed aligned p_fire (< 5°, < 40 m) | 0.934 ± 0.005 | 0.900 ± 0.009 | 0.805 ± 0.027 | ≥ 0.80 | yes |

Trigger not lost (aligned 0.93 ≥ 0.5; CSV `fire` 2.1 shots/s). s4 does not meet the carried
condition; carried still possible only at s5 and s6 both.

## Reading (mean ± sd over 4 episodes; (z) vs 584 s4)

- Reserve: 10.8 shells by 3 s (−0.8), 15.2 by 5 s (+0.2): the opening salvo is still a full
  reserve. Emptied by 3 s 0.125 vs 0.211 (−2.3), whole episode 0.648 vs 0.711 (−2.2); first empty
  reserve p50 4.7 s vs 4.5 s (+0.4). Dry among the living at 10 s 0.94 vs 0.95.
- Trigger: aligned & close 0.934 vs 0.900 (+6.7, n 188 < 300: under the noise floor of the
  ratio); off-axis 0.683 vs 0.630 (+0.6); deterministic fires off-axis 0.61. Selectivity ratio
  1.36 (584 s4 1.39).
- Shooting: hit/shell 0.315 vs 0.298 (+1.2); 2.78 shots per tank-second; share fired < 5° 0.45,
  ≥ 20° 0.17 (same as 584).
- Aim and heads: turret < 5° 0.345 (584 s4 0.377); σ canon p50 0.025 / 0.026, none at the cap;
  |μ| canon p50 0.05, no saturation; p_zoom 0.81.

## Conclusions

- Established at s4: no restraint. Opening salvo and off-axis trigger equal to 584 s4 within the
  episode sd; the rule's two restraint conditions fail.
- Within noise: hit/shell +0.017; fewer tank-episodes emptied by 3 s (−2.3 se, 4 episodes).
- Episodes at side 290 last 9.4 s: most tanks die within the first reserve, so a kept shell
  rarely gets used here.

## Next

s5 (≈ 01:45) and s6 (≈ 02:55), side 290, same settings; mechanism check at s6: critic price of
one shell through its memory (≥ 0.15).
