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
- 2026-12-22 18:16, [measured] (`probes/save_3.md`): the joint-training rule's early-stop probe, save_3 (81 k),
  sampled, the game's spawn, 10 shells for all, 32 tanks, 32 episodes, sides 550 / 1000: armed p_fire at 20° or more
  off the nearest target 0.670 ± 0.014 / 0.664 ± 0.021 (sd over episodes, n 5 040 / 5 169), above 0.5 on 0.941 /
  0.930 of those decisions: **the early-stop condition is met**. By angle < 2° … > 90°: 0.71 / 0.72 / 0.71 / 0.67 /
  0.65 / 0.69 / 0.68 at side 550, the same within 0.02 at side 1000; first empty reserve 2.3 s (median), emptied by
  3 s 0.93 / 0.95 of tank-episodes, hit per shell 0.018 / 0.003. 588 save_3, same reading: 0.770 / 0.764 at 20° or
  more off, above 0.5 on 1.000; the 0.10 gap is attributed to neither lever (confounded, one seed). `ev=8372b4cf on=physics,action,episode,network,distribution,probe chk=3ca0f9db`
