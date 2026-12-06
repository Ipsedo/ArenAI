# train_569_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-06 06:32:21 |
| commit at launch | `095064fa` — docs(plan): give the aim shaping credit to the aim heads only |
| commits ≤ 90 min after | `d60512c7` |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_569_ppo_liquid` on ElMatador |

## Established facts

- CSV 166 k (one seed, single variable vs 568): hit / kill / fire / dry / curriculum ≡ 568 at equal index within noise (bin 1 at 148 k vs 135 k); Hd ≈ H(zoom) drops early (< 0.60 at 56 k vs 193 k in 568); no game evidence yet — [analysis](analysis.md).
- Probe s6 side 500 vs 568 s6: Hd drop = p_zoom 0.78 vs 0.61 (prediction met), coupled with the trigger (corr 0.81): p_fire up at every angle, ratio 1.26 vs 1.21 (noise), det. off-axis 0.86 vs 0.65, emptied 0.90 vs 0.84; turret<5°, σ canon, hit/shell equal — [probe](probes/save_6.md).
