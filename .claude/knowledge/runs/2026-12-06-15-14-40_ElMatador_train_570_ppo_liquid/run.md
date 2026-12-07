# train_570_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-06 15:14:40 |
| commit at launch | `37d5f521` — feat(agent): default the aim shaping scale to 1 |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_570_ppo_liquid` on ElMatador |

## Established facts

- 2026-12-06, CSV 75 k ([analysis](analysis.md)): 568 + aim shaping scale 100 → 1 (single variable). KL regime, Hc drop and α canon_x rise of 568 absent (skip 0 vs 0.07, Hc −0.06 vs −0.34 at 60–76 k) — optimisation statistics on 567's trajectory; hit / kill/ep 0.276 / 9.5 between 567 (0.261 / 8.9) and 568 (0.316 / 14.5); bin 1 not open. Sweep not measurable from the CSV.
- 2026-12-06, probe s2 vs 568 s2, side 500 ([probe](probes/save_2.md)): no sweep (one-sign 0.58 vs 0.55, random 0.56); turret aims worse than 568 (turret<5° 0.41 vs 0.61, σ canon_x 0.27 vs 0.12, hit/shell 0.13 vs 0.21); both dump the reserve in ≈ 3 s.
- 2026-12-06, CSV 133 k: bin 1 still closed (567 opened 105 k, 568 135 k); hit 0.344 ≈ 568 0.348, kill/ep 15.2 vs 17.4 / 567 11.1 at 110–134 k; Hc −0.35 and kl 0.024 rising since ≈ 90 k (skip ≤ 0.002, no KL regime); single-row ev −6.3 at 111 k after a fire dip (0.18) — isolated, recovered next row.
- 2026-12-06, probe s0 / s4 side 500, 8 episodes ([probe](probes/save_4_panorama.md)): no sweep (one-sign 0.558); panorama encodes the side of the nearest enemy at AUC 0.844 < 60 m and 0.689 at 60–100 m (s0 0.616 / 0.551; 568 s11 0.741 / 0.534) and the turret reads it (swap Δ turret<5° −0.084, ≈ 3.3 se; hits/tank-s −32 %); aim still below 568 s4 (turret<5° 0.51 vs 0.61).
- 2026-12-06, CSV 253 k: bin 1 opened at 163.6 k (567 105 k, 568 135 k), p_bin_1 0.77 at 240–253 k, bin 2 closed (568 opened ≈ 225 k). Train hit plateau 0.31–0.35 since ≈ 120 k (0.322 at 240–253 k), kill/ep 16.2 (140–160 k) → 12.5 as the side grew 285 → 357; over the bin-0/1 period ≈ 567 (hit 0.33 vs 0.32–0.33, kill 13–14 vs 14), below 568 (0.35 / 17). Fire 1.08 → 0.84 and episodes 30 → 33 s (567-like lengthening); Hc back up −0.38 → −0.23 since 200 k with α floored (1e-4); skip 0.03–0.05.
- 2026-12-07, game match save_9 (≈ 243 k) vs 568 s13 and 567 s32, sides 1000 / 500 ([match](matches/save_9.md)): keeps its reserve (dry at 10 s 0.20 / 0.37 vs 568 0.85 / 0.77, 567 0.32 / 0.42; all_dry ends 1 / 16), but side 500 combat below (kills/tank 0.23 vs 0.36 / 0.30, hits/tank 4.68 vs 6.12 / 6.28, player killed 0.50 vs 0.75 / 0.62); side 1000 ≈ 567 s32; no sweep, slow turret ⟹ predicted not better than 567 s32.
- 2026-12-07, CSV 516 k ([analysis](analysis.md)): bin 2 opened at 352.4 k (567 376 k, 568 225 k), bin 3 still closed (568 448 k). Break at ≈ 480 k: teacher back to bin 0 (p 0.29 → 0.70, side 438 → 290) then hit 0.357 → 0.437, kill/ep 15.4 → 22.1, miss 21 → 17.3 m, episodes 58 → 102 s (567-like shell saving). At equal side (bin 0, ≈ 290) hit 0.34 (110–160 k) → 0.44 (516 k), beyond sd; equal-index lead over 567 / 568 (0.41 vs 0.35 / 0.36 at 480–516 k) is side-confounded (306 vs 419 / 514).
- 2026-12-07, game match save_19 (≈ 513 k) vs 570 s9 and 567 s32, sides 1000 / 500 ([match](matches/save_19.md)): side 500 better than s9 beyond sds (kills/tank 0.39 vs 0.23, hit/shell 0.32 vs 0.25, tanks without a hit 0.34 vs 0.48), combat = 567 s32 (0.39 vs 0.38) with the reserve held longer (dry at 60 s 0.64 vs 0.84, all_dry ends 1 vs 4); side 1000 flat for all three; gun level, no sweep ⟹ predicted ≥ 567 s32, best save of 570 so far.
- 2026-12-07, CSV 985 k ([analysis](analysis.md)): bin 3 opened at 616.7 k (567 854 k, 568 448 k), bin 4 closed; uniform 0.25 over bins 0–3 for ≈ 70 k after opening (hit 0.29–0.33). `alpha_canon_y` off its floor from ≈ 680 k (1e-4 → 3.4e-4 at 860 k, 2.5e-4 at 985 k) — elevation σ under target, only α that moved — co-moving with Hc −0.61 → −0.80 and miss 20 → 25 m. Equal index 900–985 k vs 567 (similar side 516 / 529): hit 0.383 vs 0.349, kill/ep 17.0 vs 14.4, but rows at side 440–520 show no consistent lead (within noise). Miss 22.4 → 27.3 m over 900–985 k at flat mean side, cause undecided.
- 2026-12-07, probe s36 vs s19 side 500 ([probe](probes/save_36.md)): no « canon bas » (armed elevation −1.8° vs −1.9°, share < −3° 0.34 vs 0.40) ⟹ the `alpha_canon_y` rise is σ canon_y narrowing (0.176 → 0.134) with μ centred, not an elevation drift; turret<5° 0.567 vs 0.536, hit/shell 0.374 vs 0.344, first empty reserve 14.2 vs 11.4 s — all within the 4-episode spread.
