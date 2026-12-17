# What pushes canon σ — 579 save_3 vs save_5 (2026-12-17)

- Tool `arenai_agent_sigma_gradients` (`build/` 02:36, sources of the `ce348400` fix compiled in: objects
  newer than the edited sources), CPU (GPU full with training 579: CUDA OOM on the first attempt), side 300,
  16 episodes per save: save_3 98 766 rows / 13 rollouts, save_5 104 009 rows / 14 rollouts; armed share
  0.136 / 0.143.
- Quantity: per row $g = \partial(\text{term})/\partial \log\sigma$, summed per rollout over a row class and
  divided by the rollout's rows; mean ± se over rollouts. Positive = the update widens σ.
- Known answer met: entropy-bonus push per row 2.7e-4 at save_3 (α ≈ 3.2e-4, tanh correction < 1), 9e-5 at
  save_5 (α near its floor).
- Predictions written before: « precision pull lost on armed rows » ⟹ armed rows pull σ down at save_3, not
  at save_5; « drift from dry rows » ⟹ armed pull holds at save_5 and the non-armed rows push up.

| PPO push on log σ, per row | save_3 canon x | save_5 canon x | save_3 canon y | save_5 canon y |
|---|---|---|---|---|
| all rows | −0.0128 ± 0.0037 | −0.0075 ± 0.0044 | −0.0051 ± 0.0033 | +0.0026 ± 0.0038 |
| armed rows | −0.0011 ± 0.0028 | −0.0020 ± 0.0020 | −0.0011 ± 0.0034 | +0.0000 ± 0.0020 |
| not armed rows | −0.0117 ± 0.0034 | −0.0055 ± 0.0043 | −0.0040 ± 0.0025 | +0.0026 ± 0.0029 |
| median σ | 0.231 | 0.421 | 0.206 | 0.377 |

## Reading

- Refuted, both: armed rows carry no measurable pull at either save (|mean| ≤ 0.002, within 1 se), and the
  non-armed rows pull σ down at save_3 (canon x −3.4 se), not up.
- At save_5 the expected update does not widen σ: PPO push −1.7 se (x), +0.7 se (y), entropy bonus ≈ 1e-4.
  The pull weakened from save_3 to save_5 (x +0.005 ± 0.006, y +0.008 ± 0.005): within noise.
- Established: the entropy bonus is 25–50× smaller than the PPO term; it does not drive σ.
- Scope: a frozen checkpoint, side 300 only, one probe distribution; the rise of σ between saves is not
  explained by the expected gradient at either end. Undecided: σ moved as a side effect of updates of the shared
  trunk (features under the σ head changing for μ or the trigger), or through dynamics not seen at a frozen
  checkpoint (bin mixture, optimiser). Next measurement: at inference, σ head of save_5 on features of save_3
  and the converse, same inputs (head vs features).
