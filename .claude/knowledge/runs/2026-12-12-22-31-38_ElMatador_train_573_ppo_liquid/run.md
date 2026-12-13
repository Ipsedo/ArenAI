# train_573_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-12 22:31:38 |
| commit at launch | `60b3885b` — feat(agent): cubic response of the turret heading jump |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_573_ppo_liquid` on ElMatador |

## Established facts

- 458 k (save_16), train rules: bin 1 at 163 k, bin 2 at 436 k (571 261 k / 583 k); at 400–460 k hit 0.383 vs 571 0.368, kill/ep 18.6 vs 19.4, miss 22.7 vs 25.1 m, skip 0.03 vs 0.25; all $\alpha$ at floor; option B decision rule (save_48 game match) unread ([analysis](analysis.md)).
- save_16 (432 k) probe side 500 + game match (12-13): nearest < 150 m beyond 39.6° 0.555 ± 0.017 vs 571 0.59–0.63 (−4 to −7 points, protocol needs −10 at s48); game: dry at 30 s 0.28 / 0.29 vs 0.40–0.61 (571 s48, 570 s19 / s36, sides 500 / 1000, beyond sds), kills / tank and hit / shell within sds, armed within 5° 0.15 vs 0.20–0.33 (worse at side 500); probe: emptied by 10 s 0.32 vs 0.56 (571 s19, −4.9 se), off-axis trigger halved ([probe](probes/save_16.md), [match](matches/save_16.md)).
- save_16 panorama / range (existing exports): beyond 39.6° $\mu_o$ and $\mu_x$ blind to the enemy's side (|corr| ≤ 0.07; in view −0.38 / −0.45) ⟹ the jump is not driven by the panorama; off-field enemies reach the field 0.90 / 2.2 s (571 s19 0.82 / 3.3 s) as a side-blind random walk; gun leaves an on-target enemy at 2.16°/dec (571 1.02 / 0.73); shots aimed at targets > 100 m 0.57 (571 0.57–0.60), > 150 m 0.43 with hit / shell 0.17 ([probe](probes/save_16.md)).
- save_16 why the jump is side-blind (12-13): jump toward the off-field nearest credited weakly (corr 0.01–0.06 armed, ≈ 0.005 dry = 59–75 % of rows), gesture gone within 30 decisions; side AUC head inputs 0.68 / 0.59 / 0.56 (0–60 / 60–100 / 100–200 m), panorama 0.73 / 0.63 / 0.58, $\mu_o$ 0.56 / 0.51 / 0.51 ⟹ < 60 m credit-limited (M50), beyond 60 m representation-limited ([probe](probes/save_16.md)).
- save_16 dump under training rules (12-13, existing export): 41 % of shots fired at the policy's own `p_fire` < 0.5 (hit / shell 0.10 vs 0.49), removing them takes emptied 0.68 → 0.02 (accounting) ⟹ the training-rule dump, which dilutes the jump's credit (dry rows 60–75 %), is the sampled trigger's leak, priced near break-even ([probe](probes/save_16.md)).
- save_16 leak credit (12-13): firing in leak states is penalised by the trainer's advantage (−3.6 se, corr ≈ −0.014) identically at $\gamma$ 0.998 / 0.9995 / 1 ⟹ longer horizon fails its removal test for the leak; the leak is priced and learned away slowly ([probe](probes/save_16.md)).
- save_16 waste punishment (12-13): own dryness does not raise the death rate at equal arena armed share (573 s16 and 571 s48 det) ⟹ « vulnerable when dry » false under these rules; one-step reserve potential discarded (M6: ×10 shell price moves leak credit −0.010 → −0.017 and removes aligned-shot credit); aligned < 2° shots credited +0.004 (+0.5 se) ⟹ trigger credit noise-dominated ([probe](probes/save_16.md)).
- save_16 credit timescale (12-13): shell flight 2–5 decisions (not a cause); leak-trigger credit vs critic-free return grows with the block length −0.010 → −0.035 (1 → 30 decisions, −3.7 → −12 se) ⟹ the 0.1 s cadence dilutes the trigger's credit; jump toward off-field: no return signal at any block (≤ +1.9 se) ([probe](probes/save_16.md)).
- save_16 slower trigger cadence (12-13): one shell per K-decision block is a fire-rate limit (aligned shots cut as much as wasted ones in an accounting replay whose known answer failed: emptied 0.37 vs 0.68) ⟹ not proposed; waste investigation stopped with no candidate passing ([probe](probes/save_16.md)).
- save_16 reward formulation vs dump (12-13): reweighting the reward by sign, waste is punished most under hits only (−0.042 at 3 s) and credited under survival only (+0.018, +6.3 se) ⟹ pricing vulnerability more fails its removal test in the wrong direction; the dump follows from the low worth of a kept shell (571 oracle gun never dry), not from a missing reward term; hit ×3 (`34d2928d`) has no decision row ([probe](probes/save_16.md)).
- save_16 late shell use and jump on target (12-13): after 30 s, armed decisions have the nearest < 150 m off-field 0.685 (571 s48 0.415), gun within 5° 0.073 (targets median 245 m); on target the heading jump exceeds 5° on 0.311 sampled / 0.278 mean (game) of decisions ⟹ the gun holds ≈ 0.3 s; full-range per-decision jump leaks large jumps everywhere ([probe](probes/save_16.md)).
