# train_578_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-16 22:36:29 |
| commit at launch | `cd08405e` — revert(core): draw the decor shapes on the fixed 2000 m square for the decor diagnostic |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_578_ppo_liquid` on ElMatador |

## Established facts

- Row 64 of `metrics.csv` (2026-12-17 00:57, index 58 k, bin 0 only): 578 = 577 with the decor back on the fixed
  2000 m square (`cd08405e`, single variable vs 577). It learns where 576 / 577 stay flat: hit 0.034 (577) → 0.134 at
  row 24, kill/ep 0.0 → 2.25. Still behind 570 at equal index beyond the window sd: hit 0.210 ± 0.009 vs 0.251 ± 0.006,
  kill/ep 5.4 ± 0.6 vs 7.8 ± 0.2 at 43–58 k; 578 reaches hit 0.20 at ≈ 39 k, 570 at ≈ 20 k. ⟹ the decor in the
  tanks' square is what kept 576 / 577 flat at the start; the residual lag vs 570 is not attributed (the potential
  c = 1 is the expected difference, 570 vs 578 not checked as a single variable). `phi_share` 0.80 → 0.44.
- Probe save_2 (54 k, side 500 / 1000, 4 episodes, `probes/save_2.md`): behind 570 save_2 at side 500 — hit / shell
  0.070 vs 0.128 (−3.1 se), shots < 5° 0.31 vs 0.43 (−2.6 se), armed within 5° at 0–60 m 0.40 vs 0.80; same opening
  dump (every tank empties, median 2.8 s); side 1000 hit / shell 0.001. Confounded (76 code files 570 → 578), not
  attributable to the aim potential.
- 2026-12-17, probe save_2 side 500, 4 episodes, binary `build/` at e047684e + uncommitted ballistic episode end
  (`probes/save_2_side500_dry_cut.*`, GPU shared with 579): living rows after the last armed tank 6.4 % (656 / 10257)
  vs 61.8 % (18570 / 30049) at the old end rule; tail per episode 0 / 10 / 10 / 1 decisions vs 124–199; plan threshold
  ≤ 5 % not met (the two 51–54-decision episodes keep 10 decisions, 18 %). Hits after the last armed tank: 0 in all 14
  episodes of the three exports (old 4, zoom-policy 6, new 4), so no hit was cut; hits per episode 52 / 5 / 6 / 52 vs
  27 / 34 / 35 / 8, within the episode spread. `ev=e047684e on=episode,physics,probe`
