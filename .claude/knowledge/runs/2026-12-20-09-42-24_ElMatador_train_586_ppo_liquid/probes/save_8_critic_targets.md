# train_586 save_8 — the critic against its own training targets, by reserve

| | |
|---|---|
| save | 586 save_8, index 216 k |
| data | probe exports `save_8_side{290,425}` and `save_8_critic_memory_side{290,425}` (8 episodes per side, stochastic, economy 10 / 3 / 30), the save's critic value per decision |
| script | `.claude/skills/rl-hypothesis/scripts/critic_target_residuals.py <save> 0.998 0.95 <probe.csv>…` |
| targets | as the liquid PPO trainer: rewards / return-scaler sd (2.84), cut at death or truncation, GAE(γ 0.998, λ 0.95) + V; MC = the same at λ 1; residuals in reward units |

Mean residual over all decisions (known answer ≈ 0 for a fitted critic): target − V +0.10 / +0.04,
MC − V +0.49 / +0.24 (sides 290 / 425).

| reserve (shells) | 0 | 1 | 2–3 | 4–6 | 7–10 | > 10 |
|---|---|---|---|---|---|---|
| side 290 target − V | −0.07 | −0.12 | +0.02 | +0.09 | +0.09 | +0.43 |
| side 290 MC − V | −0.25 | −0.31 | +0.12 | +0.49 | +0.75 | +1.72 |
| side 425 target − V | −0.06 | −0.08 | +0.03 | +0.10 | +0.08 | +0.36 |
| side 425 MC − V | −0.19 | −0.26 | −0.01 | +0.43 | +0.65 | +1.37 |

se of a cell 0.03–0.06 (target), 0.07–0.19 (MC), over tank-episodes.

Slope on the reserve, 1–10 shells, within time bins 0–3 / 3–10 / 10–20 / > 20 s (reward units
per shell): target − V +0.027 / +0.023 / −0.002 / −0.025 (290), +0.019 / +0.032 / +0.007 / −0.010
(425); MC − V +0.172 / +0.079 / +0.023 / −0.048 (290), +0.093 / +0.177 / +0.071 / −0.044 (425).

- The critic sits close to its λ 0.95 targets at every reserve from 0 to 10 shells; the returns
  actually played rise with the reserve 4–7× faster than those targets in the first 10 s.
- The targets look ~1.9 s ahead (γλ 0.948) and take the rest from the critic's own value, while a
  shell's cost lands 9–12 s later (save_8_shell_price.md): the price in the targets is the
  critic's own price plus what happens within ~2 s.
- Limit: observational — a tank's reserve also tracks its situation (tanks that hit keep more
  shells); the counterfactual price of save_8_shell_price.md is the causal reading, this one the
  location of the loss (targets, not fit).
