# σ head vs trunk — 579 save_5 acting, save_3 shadow (2026-12-17)

- `arenai_agent_probe --shadow_save save_3` with the swapped σ-head columns (`cross_sigma_*`,
  `shadow_cross_sigma_*`), `build/` at 9:35, side 300, 8 episodes, CUDA shared with training 579; rows with
  step ≥ 30 (47 852), because each actor starts from its own random liquid state.
- Known answer met: with the same save on both sides, a head swapped onto the other side's features
  reproduces that side's σ exactly (max difference 0.0); the two sides agree to median 5e-5 after 30 decisions.
- Decomposition of $\Delta \log\sigma = \log\sigma_5(f_5) - \log\sigma_3(f_3)$, $\sigma_k$ the σ head of
  save $k$, $f_k$ its liquid output on the same observations: trunk part $\log\sigma_5(f_5) - \log\sigma_5(f_3)$,
  head part $\log\sigma_5(f_3) - \log\sigma_3(f_3)$; the other order (head on $f_5$) in brackets. ± se over
  episodes.

| rows | axis | Δ log σ | trunk part | head part |
|---|---|---|---|---|
| all | canon x | +0.408 | **+0.443 ± 0.013** [+0.352] | −0.035 ± 0.006 [+0.056] |
| armed | canon x | +0.458 | **+0.553 ± 0.021** [+0.431] | −0.096 ± 0.013 [+0.027] |
| all | canon y | +0.381 | **+0.686 ± 0.017** [+0.402] | −0.305 ± 0.011 [−0.021] |
| armed | canon y | +0.435 | **+0.837 ± 0.023** [+0.491] | −0.403 ± 0.012 [−0.057] |

## Reading

- Established: the canon σ rose from save_3 to save_5 through the liquid output under the heads (trunk part
  +0.35 to +0.84 in log, both orders, every row class), not through a drift of the σ head (−0.40 to +0.06,
  opposing the rise in canon y).
- With `save_5_sigma_grad.md` (PPO pull on log σ −0.008 to −0.013 per row, entropy bonus 25–50× smaller): the
  σ head's own update does not widen σ; the shared trunk moved for something else and σ followed.
- Unmeasured link: which term of the actor loss moved the trunk (the critic is a separate network; the actor
  trunk takes the μ, σ, trigger and zoom terms and the entropy bonus), and why the σ head does not correct it.
