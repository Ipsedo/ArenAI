# Run 570, save_36 — game match vs 570 save_19 and 567 save_32

| field | value |
|---|---|
| save | save_36 (≈ 985 k), bins 0–3 open |
| binary | `build/arenai_agent/arenai_agent_match` at `3f813b7e`; vs run `37d5f521` and vs s19's binary `66b53bac`: clang-format reformat only (`git diff -w`) |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 570; 2026-12-07 20:07 – 20:30 |
| references | 570 save_19 (best of 570 so far), 567 save_32 (best labelled); exports reused from their matches |
| requested by | the developer (« Oui, match s36 ») |

Mean ± sd over 8 matches. Bold = best per row only when the gap exceeds both sds.

| criterion / metric | side | 570 s36 | 570 s19 | 567 s32 |
|---|---|---|---|---|
| armed < 5° of a target | 1000 | 0.29 ± 0.07 | 0.24 ± 0.13 | 0.16 ± 0.04 |
| | 500 | 0.25 ± 0.12 | 0.33 ± 0.14 | 0.35 ± 0.14 |
| 1st target < 5° (s) | 1000 | 3.41 ± 1.63 | 2.22 ± 0.81 | 1.67 ± 0.46 |
| | 500 | 1.87 ± 0.34 | 1.49 ± 0.29 | **1.25 ± 0.16** |
| alive dry at 10 s | 1000 | **0.12 ± 0.09** | 0.24 ± 0.10 | 0.33 ± 0.13 |
| | 500 | **0.17 ± 0.12** | 0.31 ± 0.09 | 0.44 ± 0.11 |
| alive dry at 30 s | 1000 | 0.40 ± 0.10 | 0.43 ± 0.19 | 0.67 ± 0.10 |
| | 500 | 0.51 ± 0.11 | 0.61 ± 0.15 | 0.77 ± 0.18 |
| alive dry at 60 s | 500 | 0.60 ± 0.10 | 0.64 ± 0.11 | 0.84 ± 0.12 |
| matches ending all_dry | 1000 | 0 / 8 | 1 / 8 | 2 / 8 |
| | 500 | 3 / 8 | 1 / 8 | 4 / 8 |
| player impacts | 500 | 14.1 ± 6.7 | 17.0 ± 8.8 | 14.5 ± 9.2 |
| player 1st impact (s) | 500 | 29.5 ± 50.5 | 3.4 ± 5.0 | 2.3 ± 1.8 |
| player killed | 500 | 0.75 | 0.75 | 0.62 |
| impact distance on player (m, median) | 500 | 66.8 ± 52.2 | 39.9 ± 26.3 | – |
| hits / tank | 500 | 7.27 ± 1.52 | 6.76 ± 1.32 | 6.48 ± 2.43 |
| kills / tank | 1000 | 0.07 ± 0.07 | 0.09 ± 0.09 | 0.11 ± 0.06 |
| | 500 | 0.42 ± 0.08 | 0.39 ± 0.12 | 0.38 ± 0.15 |
| hit / shell | 500 | 0.33 ± 0.03 | 0.32 ± 0.02 | 0.30 ± 0.06 |
| tanks without a hit | 500 | 0.34 ± 0.10 | 0.34 ± 0.06 | 0.44 ± 0.12 |
| gun elevation armed (°) | 1000 | −1.49 ± 1.14 | −0.88 ± 2.01 | −2.62 ± 1.38 |
| | 500 | −1.00 ± 1.22 | −0.17 ± 1.04 | −1.72 ± 1.22 |
| sweep one-direction share | 500 | 0.54 ± 0.01 | 0.55 ± 0.01 | – |
| turret \|command\| (median) | 500 | 0.15 ± 0.03 | 0.13 ± 0.02 | – |

## Worse first
- Side 500, first target within 5°: 1.87 s vs 1.49 (s19), gap ≈ sd of each — borderline; vs 567 s32 (1.25) beyond sds. Armed time on target 0.25 vs 0.33 / 0.35, within sds.
- Side 500, all_dry ends 3 / 8 vs 1 / 8 for s19 — while fewer tanks are dry at 10 s: the reserve lasts longer early but runs out by the end of the 300 s more often.
- Side 500, first impact on the player later (median spread dominated by one match, sd 50 s); player killed equally (0.75).

## Better
- Reserve held early, beyond both sds vs s19: alive dry at 10 s 0.12 / 0.17 vs 0.24 / 0.31 (sides 1000 / 500); vs 567 s32 0.33 / 0.44.

## Equal (within sds)
- Combat at side 500: kills/tank 0.42 vs 0.39 / 0.38, hits/tank 7.3 vs 6.8 / 6.5, hit/shell 0.33 vs 0.32 / 0.30. Side 1000 flat for all three (kills/tank 0.07–0.11, 82–84 % tanks without a hit).
- Gun level (armed −1.0 / −1.5°), no sweep (one-direction 0.54), turret command slightly faster (0.15 vs 0.13).

## Prediction of the developer's verdict
s36 ≈ s19: same combat, more shells left in the first 30 s, finds the first target a bit later at side 500. Not better than s19 on what the developer weights first (finding targets, hitting the player); s19 and s36 both predicted ≥ 567 s32 on « reste dangereux », = on combat. One seed.

## Labels check
567 s32 label (« vide sa reserve très vite ») — matches its row: most dry at 10 / 30 s of the three. No label on 570 saves.

## 32 tanks, side 320 (2026-12-15 23:38–23:52, GPU free, 8 matches, seeds 0–7)

Reference for 575 save_41 at its trained spacing; binary `outputs/train_570_ppo_liquid/match_bin/arenai_agent_match`
built 2026-12-15 23:37 at `37d5f521`, export `outputs/train_570_ppo_liquid/matches/save_36_n32_side320`. Hit / shell
0.51 ± 0.02, kills / tank 0.84 ± 0.04, tanks without a hit 0.16 ± 0.07, living tanks dry at 10 / 30 s 0.06 ± 0.05 /
0.40 ± 0.11, two matches of 8 ended with every living tank dry. Table and reading against 575 save_41:
`../../2026-12-14-18-45-18_ElMatador_train_575_ppo_liquid/matches/save_41.md`, last section.
