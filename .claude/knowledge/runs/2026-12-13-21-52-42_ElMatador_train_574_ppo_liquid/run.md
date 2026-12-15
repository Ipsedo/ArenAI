# train_574_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-13 21:52:42 |
| commit at launch | `c0b7920c` — feat(agent): reward the shell's passing distance and bell the aim potential |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_574_ppo_liquid` on ElMatador |

## Established facts


- 34 k (2026-12-13, CSV, train rule, one seed): at equal index and frontier state (bin 0, 24–35 k) hit 0.207 vs 0.081 (571) / 0.152 (573), kill/ep 7.6 vs 1.5 / 2.7; kl and clip ×2 vs 571, Hc −0.06 vs +0.06. Parts 1 + 2 confounded. Detail: `analysis.md`.
- 289 k (2026-12-14, CSV, train rule): bin 1 at 78 k (571 261 k, 573 163 k), bin 2 closed; early lead gone — hit / kill/ep at 230–290 k 0.326 / 16.8 vs 571 0.333 / 16.2 (within sd), 573 0.362 / 17.1; landed miss 29 vs 22–24 m; KL regime from ≈ 100 k (skip 0.25, Hc −0.73), `alpha_canon_x` off floor from 112 k. Detail: `analysis.md`.
- save_9 (≈ 243 k, 2026-12-14, side 500 probe + game match): opening salvo ≡ 571 s19 (emptied by 10 s 0.555), worse than 571 s32 (0.348, +4.1 se); trigger less selective (near-aligned p_fire 0.61 vs 0.97, off-axis 0.21 vs 0.13); panorama swap Δ turret < 5° +0.007 (not read; 570 s36 −0.15); fire angle under 150 m tighter (1.2–1.8° vs 1.7–3.6°), no gain beyond 150 m (> 250 m hit / shell 0.06 vs 0.13); game vs 571 s32 at side 500 worse beyond sds (dry at 30 s 0.79 vs 0.60, kills / tank 0.25 vs 0.48, all-dry ends 4 / 8). Unequal training (243 k vs 864 k). Notes `probes/save_9.md`, `matches/save_9.md`.
- save_11 (≈ 297 k, 2026-12-14, side 500 probe + game match): game vs 571 s32 — reserve held (side 500 dry at 30 s 0.33 vs 0.60, no all-dry end, « canon bas » 0.06 vs 0.30), but **0 impacts on the idle player in 16 matches** (571 s32 15.9 / 9.6 per match) and kills / tank 0.35 / 0.07 vs 0.48 / 0.14 (within sds); sampled probe: salvo 13.6 shells per tank by 10 s (s9 15.2, 571 s32 15.1), trigger still less selective (near-aligned p_fire 0.48 vs 0.96); panorama not read (swap Δ +0.004); hit / shell higher under 150 m (0.60 vs 0.51 at 60–100 m), lower beyond (0.09 vs 0.13 > 250 m, within sds). Notes `probes/save_11.md`, `matches/save_11.md`.
- save_20 (≈ 540 k, 2026-12-15, game match, `matches/save_20.md`): reserve held beyond both sds against its save_11 and against 575 save_20 — side 500 living tanks dry at 30 s 0.04 ± 0.06 (s11 0.33, 575 s20 0.42), 0.57 of the tanks armed at 300 s, 6.9 shells per tank (s11 13.3), hit / shell 0.55 ± 0.06 (s11 0.33), 0.62 of the shells fired with the gun line under 3 m of an enemy (s11 0.34); kills / tank 0.32 vs 0.35 unchanged; still 0 impacts on the idle player in 16 matches; armed gun under −5° 0.31 ± 0.11 vs 0.06. One seed, parts 1 + 2 confounded. `ev=c0b7920c on=reward,match`
