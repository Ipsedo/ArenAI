# train_557_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| user | samuel |
| launch | 2026-11-27 13:44:18 |
| commit at launch | `617269ca` — docs(knowledge): record run 556 hatched wreck decoding |
| commits ≤ 90 min after | `25164f86` |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_557_ppo_liquid` on ElMatador |

## Established facts

- 2026-11-27, match s11 (303 k) vs 556 s11 same index (`matches/save_11.md`): time alive dry 0.23 / 0.40 vs 0.47 / 0.69, hit/shell at side 500 0.34 vs 0.23; but armed within 5° of a target 0.04 vs 0.14 and armed gun < −5° 0.80 vs 0.20. Dry at 10 s 0.14 / 0.20 vs 0.20 / 0.31 (within sd). One seed, before the P4 decision point (648 k).
- 2026-11-27, save_14 (378 k): the developer in game « tourne de la tourelle, le canon bas, ne vise que de près des fois ». Probe (`probes/save_14.md`): turret μ canon_x +0.62/+0.73 permanent sweep; elevation error < 100 m ≈ 0-2°, > 100 m +4 to +7° (gun too low); 85 % of shots at 100-200 m off-axis in yaw (hit 0.01-0.03); elevation oracle +9 % / +31 % hits/tank-s only. Match (`matches/save_14.md`): time alive dry 0.51 / 0.67 vs 0.23 / 0.40 at s11.
- 2026-11-27, s14 seen-vs-stop probe (`probes/seen_vs_stop.md`): at 100-200 / 200-400 m a visible target decodes from the panorama probabilities (0.77 / 0.71) but not from the main CNN (0.52 / 0.43) nor the cell (0.61 / 0.45); turret stop with target on axis 0.10 / 0.02 = no-enemy level. Far engagement fails at perception (main CNN) and integration (cell ignores the panorama at range), not at the reward of an aligned far shot. Benches: panorama encoder at its resolution ceiling (+0.05-0.07 at best); a detached supervised main-view map gives a PG head +0.07-0.15 side accuracy beyond 100 m.
- 2026-11-28, cell gradient attribution on the fire logit (ported probe, 72 rollouts/save, side 1000; 558 note `probes/trigger_collapse_cause.md` cut 6): far (≥ 200 m) fire samples pull the aligned trigger down at s14 (−3.3 se), not at s15 (−0.7); fire PG total −1.5 / +1.5 se; drive PG through the cell null (+0.5 / +0.6 se). Raw: `outputs/train_557_ppo_liquid/probes/save_1{4,5}_trigger_gradients_buckets12.json`.
- 2026-11-29, drive σ (probe `drive_sigma_*`, `outputs/train_557_ppo_liquid/probes/sigma/`): dir_y σ 0.17-0.27, μ_y +0.17 → +0.40 over s11-s21, entropy ≈ target; drive/fire RMS share of the cell push 3.2 → 1.8 (558 note cuts 7-8).
- 2026-11-29, per-term gradient attribution on the canon (ported probe, `--scope actor`, s14-s17, 24 rollouts/save, side 1000; 558 note `probes/trigger_collapse_cause.md` cut 20): entropy push on the on-target canon log σ +8 to +13 (558: +59 to +165), α_canon ≤ 1.7e-4 falling to the floor; drive PG and far off-axis fire PG on the canon σ ≤ 0.7 / ≤ 1.9 se; canon PG unresolved (close rows +2.0 se at s16 while the gun holds). Raw: `outputs/train_557_ppo_liquid/probes/canon_gradients/`.
- 2026-11-30, match s21 (567 k, D 1000) vs s14 (`matches/save_21.md`, binary from the worktree at `617269ca`): alive dry at 30 s 0.57 / 0.70 vs 0.30 / 0.47, 3/8 and 6/8 matches end all dry (0 at s14), armed gun median −20.7° at side 1000; on-target 0.06 / 0.13, touches 2.26 / 5.05, kills 0.20 / 0.37 within sd of s14. The train-rule gain at 100-200 m between s14 and s21 (`comparisons/2026-11-30_reward-landscape-557-558.md`) does not show in game.
