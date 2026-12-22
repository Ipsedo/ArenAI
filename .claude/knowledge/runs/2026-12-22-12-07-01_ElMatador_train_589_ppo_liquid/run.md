# train_589_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-22 12:07:01 |
| commit at launch | `e22cc523` — docs(decisions): tag three rows with premises the audit knows |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_589_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-22 17:55, CSV at 119 k (save_4 written 17:18), read inside the run only, train rules, born-laid spawn,
  reserves 1–19: firing rate of the tanks still holding shells, `fire / (1 − dry)`, 1.11 ± 0.09 shots/s (0–15 k) →
  2.56 (45–60 k) → 4.16 ± 0.16 (75–90 k) → 4.61 ± 0.10 (105–120 k), against a reload ceiling of 5; ep 22.3 → 6.7 s
  (episode ends when all are dry); hit 0.015 → 0.070, kill/ep 0 → 0.125, Hc 0.06 → −0.54, skip 0. Derived, not
  measured: mean armed p_fire ≈ 0.12 → 0.71 → 0.86 by rate = $10 / (1 + 1/p)$ (588 save_5 checks it: 4.6 shells/s
  measured for p 0.77–0.89), above 0.5 from ≈ 60–70 k. Mute stop not met (fire 1.74 at 90–105 k). The rule's
  early-stop probe of save_3 is not run. `analysis.md`.
