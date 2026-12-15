# train_575_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-14 18:45:18 |
| commit at launch | `abdbde2a` — feat(agent): reward a virtual shell at every decision and drop the aim shaping |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_575_ppo_liquid` on ElMatador |

## Established facts
- 58 k CSV (bin 0): smooth, `kl` ≤ 0.010, `skip` 0, `Hc` > 0; at 40–59 k hit / kill/ep 0.145 / 3.8 vs 574 0.227 / 9.6, landed miss 21.0 vs 25.0 m, `dry` within noise (`analysis.md`).
- 76 k CSV (bin 0, no bin opened): no break, `skip` 0, `kl` 0.011, `Hc` reaching 0 at 74–76 k; at 60–76 k hit / kill/ep 0.171 / 4.7 vs 574 0.238 / 10.3 (573 0.214 / 5.7, 571 0.152 / 4.1), hit gap to 574 −0.099 → −0.083 → −0.067 over 20–40 / 40–60 / 60–76 k, landed miss 20.1 m lowest of the lineage (574 24.1), `fire` 0.64 vs 0.95, `dry` 0.80 within noise; early-stop rule not met (`analysis.md`).
- save_2 probe side 500 vs 574 s2: panorama read (swap Δ turret < 5° −0.105, −5.8 se vs −0.047, −1.5 se); aim under 150 m worse (hit / shell 0.34 / 0.10 / 0.04 vs 0.52 / 0.23 / 0.17 at 0–60 / 60–100 / 100–150 m), none beyond 150 m in either; reserve dumped in ≈ 3 s in both (`probes/save_2.md`).
- Reward terms (2026-12-14 22:10): the 18:28 probe binary pays the run's reward (virtual shell and hit pay inside); s2 side 500, per tank-decision ×1e-3: landed shell bell −2.36 ± 0.43, hit pay +0.41, received −0.41, death −0.12, kill +0.03, virtual shell −0.07 ± 0.06 (0.38 of decisions at its floor, 0.043 above 5e-3) (`probes/save_2.md`); training CSV, hit pay = −`r_rcv` ⟹ kill + death + virtual shell −0.44 → +0.37 from 0–10 k to 60–76 k, virtual shell ≥ +0.37e-3 at 60–76 k (kill + death ≤ 0; 574 flat at −0.28) (`analysis.md`).
- 408 k CSV (`analysis.md`): bin 1 opens at 297 k (574 78 k); at 285–300 k and 390–408 k hit / kill/ep 0.355 / 18.1 and 0.362 / 18.8, within the row sd of 571 and 574 at equal index, under 573 on hit; landed miss 22–25 m vs 574's 26–31 m; `skip` 0.23 at 390–408 k.
- Off-axis turn against the virtual shell's floor, saves 2 / 9 / 11 / 15, side 500 (`probes/save_2.md`, `save_9.md`, `save_15.md`): « the flat far floor limits the turn » refuted — with the gun above −5° the command toward a nearest enemy beyond 22.5° is equal on the floor and on the slope (paired +0.056 ± 0.059, −0.005 ± 0.062, −0.038 ± 0.064 °/decision at saves 9 / 11 / 15); the turn is weak (0.10–0.22 °/decision of 18) and side-blind (0.50–0.51 of decisions on the right side). `ev=abdbde2a on=reward,probe`
- Bell shape read on saves 0 / 2 / 9 / 11 / 15, side 500 (`probes/save_15.md`): « top too flat » refuted (the gun stalls at a median 1.6 m, where the slope of $R$ is 97 % of its maximum; share under 1 m 0.216 → 0.240 from 243 k to 405 k); « peak too narrow » refuted (the 6–32 m well is left inward 5 times as often as untrained); « negative well too strong » refuted (p_fire 0.82–0.88 at the top, 0.10–0.17 on the floor; the idle player is hit in game). 0.76–0.88 of the missed shells leave from the well or the floor. `ev=abdbde2a on=reward,probe`
- Low gun (`probes/save_11.md`): relative elevation under −20° on 0.012 / 0.122 / 0.313 / 0.077 of decisions at saves 2 / 9 / 11 / 15 (train rules, side 500), absorbing (0.76–0.77 still below 5 s later) with a mean command of +3 to +4 °/decision further down; not paid (virtual shell at its floor, lowest critic value). Cause not established. `ev=abdbde2a on=reward,probe`
- Game match save_11 vs 574 save_11 (`matches/save_11.md`), side 500: living tanks dry at 30 s 0.65 ± 0.09 vs 0.33 ± 0.14, armed time within 5° of a target 0.08 vs 0.19, hit / shell 0.22 vs 0.33, armed gun under −5° 0.65 ± 0.17 vs 0.06, all beyond both sds and worse; idle player hit in 4 matches of 8 vs never; kills / tank 0.27 vs 0.35 within the sds. Protocol of 2026-12-14 not confirmed. Save_15 (`matches/save_15.md`): dry at 30 s 0.41 ± 0.13, armed gun under −5° 0.24 ± 0.23, player hit in 3 of 8. `ev=abdbde2a on=reward,match`
