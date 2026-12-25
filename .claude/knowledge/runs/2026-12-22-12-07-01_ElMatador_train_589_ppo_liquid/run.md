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
- 2026-12-22 18:19, training stopped by the developer at index 127 658 after the early-stop condition; last save
  save_4 (108 k); no game match.
- 2026-12-22 18:30, [measured] (`probes/save_3_fire_vs_hold.md`, offline on the save_3 exports, 10 shells for all,
  game's spawn): discounted reward to the episode's end after an armed decision that fired minus one that held (the
  action is sampled), 20° or more off the target +0.001 ± 0.007 (side 550) and −0.014 ± 0.006 (side 1000), all armed
  −0.003 ± 0.007 / −0.007 ± 0.004; shuffled-label placebo −0.0003 ± 0.0072. 588 s3 / s5, same reading: 20° or more
  off +0.012 ± 0.037, +0.034 ± 0.032, +0.010 ± 0.020; within 5° +0.29, +0.62, +0.21 (5–10 se). A shot off target
  loses nothing measurable against a held shell; 589 s3's aligned shot earns nothing measurable either. The all-dry
  end pays 0.49 / 0.53 per living tank on the last step, 0.88 / 1.00 of the reward collected in the probe. The climb
  from 0.12 to 0.5 (0–60 k) is not measured. `ev=8372b4cf on=reward,episode,physics,action,network,distribution,probe chk=815b2b51`
- 2026-12-25 22:10, [measured] (`probes/save_3_fire_vs_hold.md`, correction): the fire − hold figures of 2026-12-22 18:30 are void, their difference reads the situation and not the shot; read from the shot's own draw, 589 s3 at 20° or more −0.003 ± 0.005 (side 550) / −0.009 ± 0.006 (side 1000): a shot off target still earns the same as a held shell; 588's aligned shot no longer reads above it on those exports. `ev=e22cc523 on=reward,episode,action,probe`
