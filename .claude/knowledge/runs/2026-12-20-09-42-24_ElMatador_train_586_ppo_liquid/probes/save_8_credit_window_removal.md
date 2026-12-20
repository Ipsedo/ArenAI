# train_586 save_8 — removal tests of the credit window on the trigger's signal

| | |
|---|---|
| save | 586 save_8, index 216 k |
| data | probe exports `save_8_side{290,425}` and `save_8_critic_memory_side{290,425}` (8 episodes per side) |
| scripts | `.claude/skills/rl-hypothesis/scripts/fire_advantage_by_lambda.py`, `critic_lambda_removal.py` (`<save> [0.998] <probe.csv>…`) |
| reading | among armed decisions, fire gap = E[A \| fired] − E[A \| held] in reward units, se over tank-episodes; advantages as the liquid PPO trainer (rewards / sd 2.84, cuts, γ 0.998) |

Armed fire gap, enemy < 5° / 5–20° / ≥ 20° off the gun:

| variant | side 290 | side 425 |
|---|---|---|
| current: critic as saved, advantage λ 0.95 | +0.28 / +0.08 / **−0.12** | +0.27 / +0.04 / **−0.09** |
| advantage λ 0.99 | +0.45 / +0.06 / −0.24 | +0.44 / +0.05 / −0.15 |
| advantage λ 1 (limit) | +0.60 / −0.01 / −0.36 | +0.55 / +0.04 / −0.20 |
| critic fitted on λ_V 0.99, advantage λ 0.95 | +0.28 / +0.07 / −0.23 | +0.28 / −0.01 / −0.16 |
| critic fitted on λ_V 0.995, advantage λ 0.95 | +0.28 / +0.06 / **−0.25** | +0.28 / −0.02 / **−0.17** |
| critic fitted on λ_V 1 (limit), advantage λ 0.95 | +0.29 / +0.05 / −0.27 | +0.30 / −0.04 / −0.18 |

se 0.03–0.05 (critic variants), up to 0.06 (advantage λ 1). sd of the advantage per decision at
advantage λ 0.95 / 0.99 / 1: 0.87 / 2.00 / 3.71 (≥ 20°, side 290).

- Long critic targets with the advantage at λ 0.95: the off-axis gap doubles (−0.12 → −0.25,
  −0.09 → −0.17 at λ_V 0.995), the aligned gap unchanged, se barely up.
- A longer advantage window: off-axis −0.36 at the limit, but the aligned gap doubles too and the
  per-decision noise ×4.
- Limits: the fitted critic is approximated as V + E[G^λ_V − V | reserve, 3 s time bin],
  cross-fitted on the other half of the episodes; observational (the reserve tracks the situation);
  side 290 / 425 only — the game's opening salvo on far aligned targets is not read here.
