# train_561_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-11-30 08:14:20 |
| commit at launch | `bff34760` — refactor(core): drop the unused per-tank vision view-projection buffer |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_561_ppo_liquid` on ElMatador |

## Established facts


## Facts

- 2026-11-30, CSV at 236 k: D bound identical to 557/558/560 up to D 600 (232.8 k), not yet discriminating (557 reached D 650 at 267 k, D 700 at 281 k; 560 never reached D 700). Train hit (rolling, se of 10-row blocks ≈ 0.001-0.003): 150-200 k 0.138 vs 557 0.174, 560 0.123; 200-236 k 0.133 vs 557 0.169, 560 0.104. Between 560 and 557; no game verdict.
- 2026-11-30, game s11/s14 vs 557 (`matches/save_14.md`): s14 combat = 557 s14 (hit/shell 0.18 / 0.29 vs 0.18 / 0.30, kills/tank 0.18 / 0.36 vs 0.18 / 0.39), on-target ×2 and gun level (armed < −5° 0.12 vs 0.68), dries a bit sooner (dry at 30 s 0.37 / 0.60 vs 0.30 / 0.47, within sds); s11 dries much sooner than 557 s11. P10 not met at s14; s21 decides. Clearly above 560 (vision was 560's failure).
- 2026-11-30, game s21 vs 557 s21 (`matches/save_21.md`): hit/shell 0.27 / 0.38 vs 0.17 / 0.29 and dry at 30 s 0.28 / 0.37 vs 0.57 / 0.70, both beyond sds; kills/tank 0.24 / 0.46 vs 0.20 / 0.37 within sds; no all_dry end; gun level (+4°). Improves s14 → s21 while 557 regresses. P10 literally not met (kills within sds, s14 equal).
- 2026-11-30, developer's decision on P10: « Le garder » — potential kept despite kills/tank within sds.
- 2026-11-30, train CSV 500-850 k vs 557 500-600 k (same D): fire 0.17 vs 0.54, hit 0.36 vs 0.26, fire·hit 0.06 vs 0.14, kill/episode 17.8 vs 24.1; fire plateaus from 500 k (not zero).
- 2026-11-30, game s30 (`matches/save_30.md`): regression vs s21 — shells fired/tank 3.55 / 9.23 vs 12.25 / 16.38 and armed on target 0.04 / 0.05 vs 0.13 / 0.12 beyond sds, « canon bas » back (armed −24 / −26°), kills/tank 0.12 / 0.36 vs 0.24 / 0.46 within sds; hit/shell 0.62 / 0.67 and full reserve are the same rarity of shots. s21 = best 561 save. Potential is pure aim geometry: « missed shot lowers P » refuted; mechanism open.
- 2026-11-30, train CSV 815-904 k: fire 0.14 → 0.42, fire·hit 0.055 → 0.137, while side fell 824 → 640 (confounded); at side ≈ 650 still below 557 (fire 0.42 vs 0.66, kill 17.9 vs 23.8).
- 2026-11-30, game s33 (`matches/save_33.md`): trigger recovered (shells/tank 10.6 / 17.1 ≈ s21, on target 0.14 / 0.12 ≈ s21), kills 0.20 / 0.52 ≈ s21 within sds, reserve better (dry at 30 s side 500 0.16 vs 0.37 beyond sds), gun lower than s21 beyond sds (armed −5 / −4°, < −5° 0.49 / 0.46). s30 collapse transient; trigger oscillates.
