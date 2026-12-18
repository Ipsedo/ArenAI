# Is the armed gun elevation command restored toward its mean? — run 580, save_0 … save_26

| field | value |
|---|---|
| date | 2026-12-18 |
| question | does the armed canon_y μ drift unrestored once the canon α sits at its floor (lead of `update_push_canon_y.md`)? |
| instrument | `arenai_agent_sigma_gradients` without `--kl_breakdown` (build of 2026-12-18 01:36, same model code as `66e9a1a0`), GPU alone, side 1000, 4 stochastic episodes per save |
| reading | armed rows (`armed`, step ≥ 10): mean μ canon_y, se clustered per tank × rollout; σ canon_y median; `alpha_canon_y` from `metrics.csv` at the save's index |
| prediction | lead true ⟹ save-to-save moves of μ mean-revert before the α floor (≤ s5) and not after |
| exports | `outputs/train_580_ppo_liquid/probes/mu/save_K_side1000.csv` |

| save | μ armed | se | σ med | α canon_y |
|---|---|---|---|---|
| 0 | −0.001 | 0.000 | 0.30 | 1.0e-3 |
| 1 | 0.020 | 0.006 | 0.28 | 7e-4 |
| 2 | 0.023 | 0.009 | 0.34 | 4e-4 |
| 3 | 0.033 | 0.008 | 0.34 | 3e-4 |
| 4 | 0.022 | 0.006 | 0.32 | 2e-4 |
| 5 | 0.039 | 0.009 | 0.31 | 1e-4 |
| 6 | 0.008 | 0.008 | 0.32 | 1e-4 |
| 7 | 0.005 | 0.006 | 0.27 | 1e-4 |
| 8 | 0.015 | 0.009 | 0.22 | 1e-4 |
| 9 | 0.034 | 0.008 | 0.29 | 1e-4 |
| 10 | 0.070 | 0.009 | 0.31 | 1e-4 |
| 11 | 0.082 | 0.010 | 0.28 | 1e-4 |
| 12 | 0.016 | 0.004 | 0.27 | 2e-4 |
| 13 | 0.055 | 0.007 | 0.20 | 2e-4 |
| 14 | 0.052 | 0.008 | 0.26 | 2e-4 |
| 15 | 0.031 | 0.008 | 0.30 | 2e-4 |
| 16 | 0.052 | 0.008 | 0.24 | 2e-4 |
| 17 | 0.009 | 0.005 | 0.28 | 2e-4 |
| 18 | −0.004 | 0.006 | 0.19 | 2e-4 |
| 19 | 0.015 | 0.007 | 0.27 | 2e-4 |
| 20 | 0.047 | 0.010 | 0.22 | 2e-4 |
| 21 | −0.002 | 0.005 | 0.19 | 1e-4 |
| 22 | 0.012 | 0.005 | 0.10 | 2e-4 |
| 23 | 0.021 | 0.006 | 0.10 | 2e-4 |
| 24 | 0.036 | 0.007 | 0.08 | 3e-4 |
| 25 | 0.051 | 0.008 | 0.06 | 4e-4 |
| 26 | 0.001 | 0.005 | 0.06 | 5e-4 |

## Reading

- Lead refuted: regression of $\Delta\mu_{k+1}$ on $\mu_k$ has slope −0.97 (r −0.74, n 7) over s0–s7 and
  −0.80 (r −0.63, n 19) over s7–s26. μ is restored toward ≈ 0.03 save to save, with the canon α at
  its floor; it does not accumulate (s11 0.082 → s12 0.016). Save-to-save sd 0.027 vs median se 0.007.
- The entropy pull on μ ($\approx -2\alpha\tanh\mu$ for the tanh-squashed entropy) was never material:
  canon α starts at 1e-3 and reaches 1e-4 by s5. The α floor and the −1 entropy target do not
  explain the elevation bias.
- Remaining fact: armed μ canon_y > 0 (gun down) at 24 of 27 saves, mean ≈ +0.03; a small
  permanent bias, not an onset.
- New symptom: σ canon_y collapses late, 0.19 (s21) → 0.06 (s25–26), while α canon_y rises off
  its floor (1e-4 → 5e-4), the −1 target being reached at σ ≈ 0.09.
- Open: how a permanent μ of ≈ +0.03 on a rate command becomes the −30° deterministic armed
  elevation of s11 (the det probes stop at s11).
