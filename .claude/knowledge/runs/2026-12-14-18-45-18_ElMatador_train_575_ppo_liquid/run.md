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
- save_2 side 500 vs 574 s2, off-axis turn (`probes/save_2.md`): gun on the virtual shell's floor on 0.41 of decisions vs 0.62 (−6.3 se), off the floor within 1 s 0.167 vs 0.071 (+6.6 se); command toward the nearest beyond 22.5° +0.040 vs +0.004 °/decision (+2.2 se, within noise), equal on the floor and on the slope (+0.006 ± 0.016): « the flat zone limits the turn » not met at 54 k; within 5° the command toward the target is 0.039 vs 0.737 °/decision (−9.7 se). `ev=abdbde2a on=reward,probe`
- save_9 (243 k) side 500, 32 episodes, save_0 as control (`probes/save_9.md`): « the flat zone of the virtual shell limits the turn » refuted — beyond 22.5° the command toward the nearest is +0.131 ± 0.021 °/decision on the floor vs +0.117 ± 0.038 on the slope (paired +0.014 ± 0.039; untrained 0.000); that turn is weak (1.3 °/s of 180) and side-blind (0.506 of decisions on the right side, corr −0.003 ± 0.012); 575 vs 574 s9 beyond 22.5° +2.4 se, within noise. Reserve emptied by 10 s 0.68 (s2 0.98), hit / shell 0.233 (s2 0.053). `ev=abdbde2a on=reward,probe`
