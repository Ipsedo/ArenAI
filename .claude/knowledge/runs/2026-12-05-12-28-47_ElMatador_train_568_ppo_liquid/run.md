# train_568_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-05 12:28:47 |
| commit at launch | `801b4d17` — feat(agent): train the aim shaping out of the GAE |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_568_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-05, CSV at 104 k ([analysis](analysis.md)): single variable vs 567 (aim shaping one-step, out of GAE and critic, c 100). Bin 0 at equal index: hit 0.337 vs 0.288, kill/ep 16.5 vs 11.0 (one seed, within seed spread); kl 0.035 vs 0.021, skip 0.11 vs 0.004 (KL regime from ≈ 30 k); `alpha_canon_x` turns up at ≈ 67 k (turret-yaw entropy under target; 567 decayed monotonically); no bin-1 opening yet (hit still rising).

- 2026-12-05, probe save_3 side 500 with swapped panoramas, vs 567 save_3 ([probe](probes/save_3.md)): panorama not read by the turret in either run (turret<5° −0.04 / −0.06 ≈ 1 episode sd); at equal index 568 aims and hits more (turret<5° 0.63 vs 0.49, hits/tank-s 0.22 vs 0.07, hit/shell 0.21 vs 0.11) with turret-yaw σ ×3.9 narrower (0.074 vs 0.285).
- 2026-12-05, swap probes save_4 / save_5 side 500 ([probe](probes/save_4_5_swap.md)): panorama still not read (turret<5° −0.09 / −0.05 when swapped, ≤ 1.4 combined sd, turret command unchanged; same small negative Δ as 567); turret-yaw σ 0.066–0.096, no collapse trend s3–s5.
- 2026-12-05, probes save_6 / save_7 side 500 ([probe](probes/save_6_7_swap_trigger.md)): CSV `Hd` drop 0.674 → 0.604 (135–210 k) is the zoom ($H_b(0.71)=0.602$, p_zoom 0.60 → 0.71 at s7), not the trigger; trigger weakly selective, ratio aligned/off 1.03 → 1.22 (s3 → s6), 1.17 at s7; swap: global turret<5° unchanged (not read by the plan rule), but at nearest < 60 m gun within 5° drops 0.39–0.48 → 0.28–0.37 when swapped at s4–s7 (567: no drop) — lead of short-range panorama reading, not established.
- 2026-12-05, s7 swap with 16 episodes: < 60 m lead refuted (Δ −0.036, 0.9 se); uniform swap Δ ≈ −0.05 on turret<5° (2.6 se), same size as 567's 4-episode Δ ⟹ no 568-specific panorama reading at s7.
- 2026-12-05, CSV at 306 k ([analysis](analysis.md#update-at-306-k-2026-12-05-2144-running-save_11)): bin 2 opens at 224.8 k (567 375.8 k), side 424 vs 340; episodes stay 24–25 s with fire 1.39 (567 lengthens to 64 s, fire 0.69); α canon_x 3.3e-3 and α canon_y 1.2e-3 still rising (turret entropy under target, ×33 567's floor); skip 0.165.
- 2026-12-05, probe save_11 side 500 ([probe](probes/save_11.md)): no turret σ collapse — σ canon_x 0.068 / canon_y 0.057 stable since s5 (target −1 nats ⟹ σ 0.091), the rising α canon is a stalemate at ≈ 0.75× target σ; trigger turns selective (ratio 1.15 → 1.65, off-axis p 0.47); hits per tank-s 0.49, hit/shell 0.32; turret<5° 0.69 → 0.57.
- 2026-12-05, game match save_11 vs 567 save_32, sides 1000 / 500 ([match](matches/save_11.md)): reserve dumped — dry at 10 s 0.84 / 0.94 vs 0.32 / 0.42, all_dry ends 7/8 and 8/8 ⟹ worse on « reste dangereux »; finds targets more (armed < 5° 0.34 vs 0.15 at 1000), gun level (−0.4°), less sweep; side 500 kills the player 7/8 at 4.4 s; predicted not better than 567 s32.
- 2026-12-05, probe s0 / s11 side 500 with encodings + s11 swap, 8 episodes ([probe](probes/save_11_panorama.md)): actor panorama encoding decodes the side of the off-field nearest enemy < 60 m at AUC 0.741 (s0 0.559, shuffled 0.47, main view 0.584; head inputs 0.742) — first in the lineage (562 s15 0.499); not beyond 60 m (0.53). Swap at s11: turret<5° 0.69 → 0.60 (≈ 2.8 se, up from −0.05 at s7), hit/shell 0.33 → 0.29 ⟹ turret starts reading the panorama. No sweep at any save (one-sign 0.58–0.61; 562 s15 0.90).
- 2026-12-05, game match save_13 (351 k) vs s11 and 567 s32 ([match](matches/save_13.md)): still dumps (dry at 10 s 0.85 / 0.77 vs 567 s32 0.32 / 0.42, all_dry 14/16); side 500 better than s11 (dry at 10 s 0.94 → 0.77, hits/tank 4.95 → 6.12) and ≈ 567 s32 on combat (hit/shell 0.29 = 0.29, kills 0.36 vs 0.30); side 1000 unchanged; gun level, no sweep ⟹ predicted not better than 567 s32.
