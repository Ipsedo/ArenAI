# 585 save_9 — economy gates: refund window (lead B), critic shell price (lead D)

2026-12-20. Leads from the economy/reward idea search after 585 (restraint not learned under
death-on-dry). Binary: `build/arenai_agent_probe` at `14467c65` + uncommitted probe column
`value_one_shell_less` (critic value on the same step with the reserve input lowered by
1/max_shells, same liquid state). Side 290, 8 episodes, stochastic, GPU free.
Export: `outputs/train_585_ppo_liquid/probes/save_9_side290_vless.{csv,log,_shots.csv,_rewards.csv}`.

## B — refund window (shells per hit ρ)

Hit per landed shell by angle at fire (group hits shared), `_shots.csv`:

| export | <5° | 5–20° | ≥20° | all |
|---|---|---|---|---|
| 584 s5 side 290 (n 1131 / 715 / 424) | 0.465 ± 0.015 | 0.197 | 0.009 | 0.296 |
| 584 s5 side 425 | 0.381 ± 0.015 | 0.089 | 0.011 | 0.231 |
| 585 s5 side 290 | 0.228 ± 0.018 | 0.048 | 0.000 | 0.101 |
| 585 s9 side 290 (n 398 / 605 / 490) | 0.276 ± 0.022 | 0.067 | 0.003 | 0.102 |

- A shot repays its shell iff ρ·h > 1. At ρ = 2 no angle bin repays, aligned included
  (2 × 0.465 = 0.93 at 584 s5; 0.55 at 585 s9): every policy drains the reserve.
- Window where aligned repays and ≥ 20° does not: 584 s5 2.2–2.6 < ρ < ~90; 585 s9 3.6 < ρ < ~300.
  5–20° repays from ρ ≈ 5 (584) / 15 (585).
- Policy mix (all shots) repays from ρ ≈ 3.4 (584 s5 side 290), 9.8 (585 s9).
- Verdict B: eligible — a window exists. Respawn-era trials of ρ 2–20 (archive) are void evidence
  under the current rules.

## D — critic price of one shell, V(s, n) − V(s, n−1)

Armed-or-not decisions step ≥ 10, reserve > 0, n 4771; return-scaler sd 0.797 (reward units).

- Price mean 0.0001 (se < 0.0001), median 0.0000; 0.0001 at 1 shell left, 0.0004 at > 10.
  By angle (armed): < 5° 0.0003, 5–20° 0.0001, ≥ 20° 0.0000.
- Reference: pay of a ≥ 20° shot 0.49 × 0.003–0.009 ≈ 0.002–0.004. Prediction if D right:
  price > 0.004. Refuted: price 0.0001, 40× below.
- The critic value does fall with the reserve across decisions (−0.02 at > 10 shells, −0.31 at
  ≤ 5), but through its recurrent state, not the current reserve input: that gap is
  observational (reserve ≡ time to dry death) and cannot be read as a per-shell price.
- Limit: a one-step input change on the liquid state; the critic may carry the reserve only in
  its state. A_fire as proposed uses exactly this one-step difference, so the limit does not save
  lead D.
- Verdict D: ineligible — no price at the trigger to transmit.
