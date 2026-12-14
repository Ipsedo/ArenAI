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
