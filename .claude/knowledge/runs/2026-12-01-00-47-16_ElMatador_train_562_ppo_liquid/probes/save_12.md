# 562 save_12 — probe (2026-12-01)

Run 562, save_12 ≈ 324 k, D 750 (run running, GPU shared with it). Binary `build/arenai_agent/arenai_agent_probe` built
00:41 from the working tree that became `48b3ac5f` (= run commit; script labels it `3e7ca018` by mtime; all sources
≤ 00:39:45, clean tree, `make` up to date ⟹ `--force`). Train rules, 32 tanks, 4 episodes × sides 550/1000, stochastic.

Reference: 557 s14 (≈ 378 k, **D 850**, re-analysed with `--analyze-only`) — the only standard probe of the lineage; 561
has none. D and index differ: gaps below are indicative, not at equal D.

| side | measure | 562 s12 | 557 s14 |
|---|---|---|---|
| 550 | p_al / p_off | **0.888** / 0.057 | 0.824 / **0.052** |
| 550 | hit/shell | 0.191 | **0.278** |
| 550 | shots < 5° | 0.259 | **0.440** |
| 550 | turret < 5° | 0.083 | **0.138** |
| 550 | σ canon x / y | 0.378 / 0.255 | 0.185 / 0.078 |
| 550 | % emptied, empty_s | 0.711, 9.1 s | **0.516, 11.4 s** |
| 1000 | p_al / p_off | **0.849** / 0.054 | 0.841 / **0.033** |
| 1000 | hit/shell | 0.115 | **0.172** |
| 1000 | shots/s | 0.556 | 0.379 |
| 1000 | turret < 5° | 0.080 | **0.104** |
| 1000 | % emptied, empty_s | 0.812, 13.3 s | **0.703, 19.3 s** |

## Reading

- Trigger selective (ratio 15.6 / 15.8, n aligned&close 400 / 189 — side 1000 under the ~300 floor): the CSV's low fire
  rate at D 300-600 is not a dead trigger. Deterministic aligned p > 0.5 only 0.36 / 0.24: partly mute in game.
- Aim worse than 557 s14: turret within 5° 0.08 vs 0.10-0.14, aligned shot share 0.23-0.26 vs 0.34-0.44, hit/shell
  ×0.67-0.69. Hit/shell of aligned shots 0.50 / 0.35 vs 0.53 / 0.44: what is aligned lands about as well.
- Gun σ not sharpened: canon σ_x 0.38, σ_y 0.26 (p10 0.03 — sharp only on a minority of states) vs 0.19 / 0.08.
- Turret sweep present (μ canon_x mean −0.75, |μ| p50 0.91, opposite direction to 557's +0.74); μ canon_y ≈ 0.01.
- Dump: 71-81 % of tank-episodes empty the reserve, median 9-13 s.

## Conclusions

- Established (train rules): selective trigger; wide canon σ; aim and hit/shell below 557 s14.
- Undecided: D 750 vs D 850 and 54 k fewer steps — part of the aim gap may be stage. Cause not attributable (aim
  potential and end-to-end panorama are confounded).
- Next: probe 562 at the save reaching D 850 (≈ save_14) to compare at equal D with 557 s14; σ canon trajectory over
  saves (`probe-timeline`) to see whether σ shrinks.
