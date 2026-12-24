# train_580_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-17 10:49:30 |
| commit at launch | `66e9a1a0` — feat(agent): end the training episode when no shell in flight can reach a tank |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_580_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-17, at 18 k (`analysis.md`): ep 24.4 → 11.6 s at 12–18 k vs 579; hit 0.154 vs 0.089,
  kill/ep 2.69 vs 0.70, miss 21.8 vs 26.1 m (beyond window sd); within noise of 570 at 12–18 k
  (hit 0.165, kill/ep 3.49). Hc −0.066 vs −0.007, still falling. 22.2 k steps/h (579: 24.7 k).
- 2026-12-17, at 40 k (6 k windows, bin 0, bin 1 not open): 36–42 k hit 0.244 ± 0.004, kill/ep
  8.08 ± 0.33 vs 570 0.240 / 6.99 ± 0.44 and 579 0.170 / 3.38 ± 0.44: ahead of 579 beyond sd,
  level with 570 on hit, kill/ep +1.1 over 570 (≈ 2.5 sd). Hc −0.127 (570 +0.013, 579 −0.034),
  low since 24 k (−0.16 at 30–36 k); ev 0.86, kl 0.014, skip 0. 22.6 k steps/h.
- 2026-12-17, at 140 k: bin 1 opened at 95.3 k (579: 109.7 k, 570: 163.6 k). Hit around the
  opening, windows relative to it [−18,0] / [0,12] / [12,30] / [30,45] k: 0.298 / 0.283 / 0.287 /
  0.297 (579: 0.257 / 0.222 / 0.187 / 0.222; 570: 0.349 / 0.334 / 0.315 / 0.332). Kill/ep
  11.9 / 10.6 / 11.0 / 11.9. No collapse at the opening unlike 579; level below 570 at equal
  frontier state (bin 1). Miss 20.5 → 24.8 m while mean spawn side goes 288 → 365 and p_bin_1
  reaches 0.82. Hc ≈ −0.2, steady since 60 k (570: −0.35). kl 0.019, skip 0.005. Bin 2 not open.
- 2026-12-17, game match save_5 (≈ 135 k, `matches/save_5.md`): worse than 570 s36 and s9 on
  every criterion, beyond sd. Alive dry at 10 s 0.72 / 0.65 (sides 1000 / 500) vs 0.12 / 0.17
  for s36; hit/shell 0.02 / 0.19 vs 0.14 / 0.33; 7/8 side-500 matches end all dry. The CSV gain
  over 570 on hit and kill/ep does not carry to the game at this save.
- 2026-12-17, game match save_7 (≈ 189 k, `matches/save_7.md`): within sd of save_5 on every
  criterion but the turret (median |command| 0.39 / 0.31 vs 0.18 / 0.18, one-way share 0.72 at
  side 1000); still worse than 570 s36 beyond sd: alive dry at 10 s 0.56 / 0.63 vs 0.12 / 0.17,
  hit/shell 0.05 / 0.21 vs 0.14 / 0.33. The CSV gain 135 → 189 k does not carry to the game.
- 2026-12-17, game match save_11 (≈ 297 k, `matches/save_11.md`): gun held at ≈ −20° when armed
  (median −19.0 / −20.2°, 74 % / 64 % of armed time below −5°; s7 −3.8 / −1.7°); armed within 5°
  of a target 0.08 / 0.17 (570 s36 0.29 / 0.25); alive dry at 10 s 0.53 / 0.58 (s36 0.12 / 0.17).
  Over s5, s7, s11 the run stays far below 570 s36 in game while the CSV rises.
- 2026-12-17, probe save_7 vs save_11 (`probes/save_7_save_11.md`): low gun reproduced under train
  rules at side 1000 (armed relative elevation median −13.0°, 66 % below −5°; s7 −0.1°, 32 %).
  Refuted: μ at its bound (μsat 0) and σ collapse (σ canon_y 0.289 vs 0.265 at side 1000). The
  armed μ canon_y median shifts 0.006 → 0.116. Reserve still emptied in ≈ 4 s (88–96 %).
- 2026-12-17, free readings on probes s7 / s11 (train rules, stochastic): canon_y is a rate command,
  positive lowers the gun (Δ relative elevation per decision −1.65° / −1.32° for act > 0.3, +1.68° /
  +1.55° for act < −0.3; corr −0.54 / −0.46 at side 1000). Armed μ canon_y does not follow the
  target's elevation gap (`pitch`): |corr| ≤ 0.08 at both saves and both sides; at s11 side 1000 it
  is +0.115 / +0.120 for |pitch| > 5° on both signs, with the gun at −22 to −24°. The aim potential
  pays raising a low gun: on event-free steps, reward | gun up − reward | gun down = +0.008 to
  +0.016 for a gun below −10° (both saves, both sides): the potential does not pay the drift.
- 2026-12-18, deterministic probe s7 / s11 (`probes/save_7_save_11_det.md`): at s11 the armed gun
  runs to −30.5° (side 1000) and −9.6° (side 550) without sampling noise, vs −13.0° / −2.4°
  stochastic; s7 stays at −1.7° / −0.4° (no bias). Offline advantage vs canon_y action: |corr| ≤
  0.023, within noise: the push on μ canon_y is not found in the probe's rollouts.
- 2026-12-18, 579 matches (579's `matches/save_5_save_7.md`): without the episode cut, 579 dumps at
  s5 (dry at 10 s 0.78 / 0.79) and holds the gun low at s7 (−24.6 / −12.7°): the cut is necessary
  for neither symptom.
- 2026-12-18, elevation bias timeline (`probes/elevation_bias_timeline.md`): onset between s7 and s8
  (det armed elevation side 1000 −1.7 → −9.0°), growing to −30.5° at s11; co-moves with the canon α
  reaching its 1e-4 floor (580 and 579); the KL regime is not shared by 579.
- 2026-12-18, [measured, underpowered]: one real actor update at s5 / s7 / s8 moves canon_y μ by 0 ± 0.02–0.04 σ (se), against ≈ 0.0012 σ needed to explain the bias drift — a systematic push of the update is neither seen nor excluded; per-update sd ≈ 0.07 σ makes an unrestored random walk sufficient (lead). `probes/update_push_canon_y.md`.
- 2026-12-18, [measured] (`probes/elevation_mu_restoring.md`): armed μ canon_y is restored save to save (slope of Δμ on μ −0.97 before the canon α floor, −0.80 after) — the unrestored-drift lead is refuted, and the α floor / −1 entropy target do not explain the elevation bias. μ > 0 at 24 of 27 saves (≈ +0.03). σ canon_y collapses 0.19 → 0.06 from s21 to s26.
- 2026-12-18, [measured] (`probes/elevation_bias_timeline.md`, s12 section): deterministic armed elevation at s12 −2.9° / −5.8° (sides 550 / 1000) vs −9.6° / −30.5° at s11 — the gun-down of s11 is a passing peak of armed μ canon_y, not an accumulating bias. The dump stands at s12 (emptied 0.67 / 0.80, first empty 8.0 / 9.7 s).
- 2026-12-18, [measured] (`probes/opening_shots.md`, existing probes, first 10 s): at s7 the opening salvo is fired off target and out of range — shells ≥ 5° off 0.43 / 0.70 (sides 550 / 1000) vs 570 s36 0.14 / 0.44, hit / shell 0.211 / 0.010 vs 0.434 / 0.117 — on a trigger flat against the angle (p_fire off target 0.33–0.42 vs 570's 0.05–0.14). Refuted: the critic pays the off-target opening shot — fire − hold of the fire action ≥ 5° off beyond 100 m is +0.6 to −3.0 se (GAE from the probe's sequential critic), as on 570. s12 (deterministic) is back near 570 at side 550 (0.17 off), not at side 1000 (0.48).
- 2026-12-18, [measured] (`probes/trigger_level_cause.md`): the off-target trigger of s7 is the normal stage of the lineage (every run starts flat at 0.5; 580 s11 p_off 0.13–0.21 = 574 / 575 at 243–297 k), not a flattening. At equal index the game dump is higher (alive dry at 10 s 0.53–0.56 / 0.58–0.63 vs 0.20–0.37 / 0.22–0.47 for 570 s9, 574, 575, 579 s7) from a higher trigger level in every gun state (2–3× 570 s9's shells per armed second), with a similar on-target / void ratio. 579 vs 580 at s7 (episode cut only), deterministic probe: emptied by 10 s 0.61 vs 0.38 (+6.0 se). Refuted as credit to the fire action: the critic paying off-target shots, the critic not pricing a shell (+0.018 to +0.028 per shell), the aim potential closed at the cut (+0.37 to +0.50 paid on every cut row; removed, fire − hold moves ≤ 0.03). Cut vs seed undecided.
- 2026-12-19, [measured] contact or sight, code `856926bf` (= 580's for agent / core / model), det probes s26, 8 episodes per side (`probes/save_26_side{550,1000}_det*`), hit/shell = `group_hits / group_size` per band of `fire_best_distance` (best-laid enemy, not necessarily the one hit). Side 550: < 60 m 0.658, 60–100 0.466, 100–150 0.257, 150–300 0.142, 300–600 0.148 (se ≤ 0.016). Side 1000: 0.525, 0.414, 0.220, 0.036, 0.050 (se ≤ 0.031). Up to 150 m the policy hits ≈ 45–130× the floor of 0.005 at both sides: sight and lay are not the barrier there, contact is. Beyond 150 m side 1000 falls to 0.036–0.050 while side 550 holds 0.14–0.15 at the same band: distance alone does not explain it. s12 → s26 (det, 4 vs 8 episodes): 150–300 m 0.153 → 0.142 (side 550), 0.078 → 0.036 (side 1000) — no gain at range over 14 saves, consistent with the curriculum held at sides ≤ 595 m.
- 2026-12-24, game match s19 and s26 against 570 at the same step counts ([match](matches/save_19_save_26.md)): living tanks dry at 10 s 0.40 ± 0.14 / 0.42 ± 0.17 at 513 k, 0.26 ± 0.08 / 0.30 ± 0.12 at 702 k (sides 1000 / 500; 570 s19 0.24 / 0.31, 580 s11 0.53 / 0.58) ⟹ 580 learns to keep its reserve, later than 570: no lasting gap between 570 and 580 on the reserve; dry at 30 s and 120 s, hit per shell, kills and the gun's elevation level with 570 from 513 k. What lasts is the one-way fast turret sweep (0.71–0.81 of the commands in one direction against 0.54–0.56, median command 0.46–0.60 against 0.11–0.15). The reserve emptied at 10 s by every living tank is 582's and 588's alone. One seed per run. `ev=66e9a1a0 on=reward,episode,curriculum,match`
