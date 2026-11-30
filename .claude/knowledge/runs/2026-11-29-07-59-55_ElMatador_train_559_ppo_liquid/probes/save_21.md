# train_559_ppo_liquid save_21 — probe (2026-11-29 17:04)

save_21 ≈ 567 k, D 900. Same binary as `save_13.md` (`e18fb09c` code, `--force`, unchanged since). Sides 550/1000, 4 episodes, stochastic, GPU shared with the running training.

Decision rule (run.md, written before): p_al ≥ 0.4 ⟹ split protects the trigger, keep; ≈ 0.19 (558 s21) ⟹ revert `e18fb09c`.

## vs 558 s21 (side 550 / 1000; 558 from its `probes/save_21.md` and `trigger_collapse_cause.md` cut 8, side 1000)
| | 558 s21 | 559 s13 | 559 s21 |
|---|---|---|---|
| p_al (< 5° & < 40 m) | 0.19 / 0.18 | **0.37 / 0.40** | 0.20 / 0.25 (n 483 / 355) |
| p_off (≥ 20°) | **0.003 / 0.002** | 0.042 / 0.035 | 0.008 / 0.006 |
| deterministic aligned | 0.08 / 0.025 | **0.25 / 0.12** | 0.19 / 0.09 |
| hit / shell | 0.26 / 0.21 | 0.225 / 0.182 | **0.28 / 0.25** |
| turret < 5° | 0.29 / 0.25 | 0.28 / 0.22 | 0.29 / 0.235 |
| shots / tank / s | 0.43 / 0.18 | **0.91 / 0.52** | 0.63 / 0.31 |
| 1st empty reserve median (s) | **16.2 / 24.8** | 12.1 / 17.9 | 7.9 / 15.1 |
| σ dir_y (side 1000) | 0.026 | 0.073 | **0.101** |
| μ dir_y (side 1000) | −0.04 | −0.006 | **+0.034** |

## Verdict
- Rule: p_al 0.20 / 0.25 ≈ 558 s21 ⟹ **trigger collapse not prevented**; the cell-interference hypothesis is refuted for the trigger (counts 355-483: 0.25 vs 0.18 within noise).
- New fact beyond the rule: throttle σ dir_y **recovers** 0.073 → 0.101 (558 at the same save: 0.026, ×3.9), μ dir_y turns positive; α_dir_y high in the CSV. 558 collapsed monotonically s11 → s21. The split coincides with a throttle that does not stay collapsed — not covered by the written rule.
- Deterministic aligned ×2.4-3.7 vs 558 s21 and hit/shell +0.02-0.04, but the reserve empties sooner (7.9 / 15.1 s vs 16.2 / 24.8 s).
- Game outcome unknown (M7): no match played.
