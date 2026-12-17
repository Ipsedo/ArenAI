# Run 580, save_7 and save_11 — deterministic probe and offline advantage reading

| | |
|---|---|
| saves | save_7 (≈ 189 k), save_11 (≈ 297 k) |
| binary | `build/arenai_agent/arenai_agent_probe` built at `a4a15eba`, no inference diff |
| sides, episodes, mode | 550 and 1000, 4 episodes, deterministic (μ only, as in game); stochastic exports of `save_7_save_11.md` for comparison |
| question | does a μ canon_y bias integrate into the low gun once the sampling noise is gone? |
| prediction (written before) | yes ⟹ armed gun toward −20° at s11 and already below −5° at s7 in deterministic mode |

## Armed decisions, relative elevation (median) and share below −5°

| save, side | stochastic | deterministic | μ canon_y det |
|---|---|---|---|
| s7, 550 | 2.1° / 0.21 | −0.4° / 0.31 | 0.007 |
| s7, 1000 | −0.1° / 0.32 | −1.7° / 0.34 | 0.002 |
| s11, 550 | −2.4° / 0.40 | −9.6° / 0.59 | 0.110 |
| s11, 1000 | −13.0° / 0.66 | **−30.5° / 0.80** | 0.144 |

- s11: confirmed, beyond the prediction (−30.5° at side 1000): the sampling noise of training masks
  the bias; without it the gun runs down.
- s7: refuted (median −1.7°, not below −5°): there is no bias to integrate at s7. The bias appears
  between s7 and s11.
- At s11 the bias is mostly on armed decisions (stochastic, side 1000: armed μ canon_y 0.116, dry
  0.039).

## Offline advantage reading (stochastic exports, GAE γ 0.998, λ 0.95 from the critic's values)

corr(A, (a − μ)/σ) on canon_y, the direction PPO would push μ: armed −0.023 / +0.004 (s7, sides 550 /
1000), +0.015 / +0.003 (s11); dry and all decisions |corr| ≤ 0.013. n 2 k–21 k, standard error
0.007–0.02: nothing found. Scope: the probe's rollouts, not the training batches; one checkpoint
each, not the gradient over the updates between s7 and s11.
