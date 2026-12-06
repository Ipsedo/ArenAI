# Run 568, save_11 — game match vs 567 save_32

| field | value |
|---|---|
| save | save_11 (297 k), frontier bin 2 (445–594) |
| binary | `build/arenai_agent/arenai_agent_match` at `e79a8768` (12:23), no inference/model diff vs run code `801b4d17` |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 568; 2026-12-05 21:55–21:59 (matches short: all-dry ends) |
| reference | 567 save_32 (best labelled: « je me fais tuer à chaque fois », also « vide sa reserve très vite »), exports `outputs/train_567_ppo_liquid/matches/rec/save_32_side*` (same binary family, impacts included) |
| requested by | the developer |

Mean ± sd over matches (n). Bold = better beyond nothing; only gaps beyond both sds are counted in the reading.

| criterion | metric | 568 s11 side 1000 | 567 s32 side 1000 | 568 s11 side 500 | 567 s32 side 500 |
|---|---|---|---|---|---|
| reste dangereux | alive dry at 10 s | 0.84 ± 0.09 | **0.32 ± 0.14** | 0.94 ± 0.07 | **0.42 ± 0.08** |
| | alive dry at 30 s | 0.91 ± 0.03 (3) | **0.62 ± 0.05** | 0.92 (1) | **0.84 ± 0.10** |
| | matches ending all_dry | 7/8 | **1/8** | 8/8 | **6/8** |
| | match duration (s) | 65 ± 102 | **287 ± 36** | 33 ± 58 | **111 ± 118** |
| | shells fired / tank | 11.0 ± 1.2 | 12.3 ± 2.7 | 18.1 ± 1.6 | 21.1 ± 2.8 |
| trouve | armed within < 5° of a target | **0.34 ± 0.16** | 0.15 ± 0.04 | **0.51 ± 0.15** | 0.39 ± 0.13 |
| | 1st target < 5° (s) | **1.34 ± 0.25** | 1.74 ± 0.36 | **1.16 ± 0.12** | 1.28 ± 0.16 |
| touche le joueur | impacts received | 4.5 ± 6.2 | **10.8 ± 10.6** | **13.8 ± 6.7** | 13.1 ± 9.4 |
| | player killed | 0.38 | **0.50** | **0.88** | 0.62 |
| | died at (s) | **3.4 ± 1.2 (3)** | 7.3 ± 5.0 (4) | **4.4 ± 1.4 (7)** | 5.1 ± 1.6 (5) |
| | impact distance median (m) | 54 ± 30 | **69 ± 35** | 54 ± 33 | **62 ± 46** |
| touche / tue | hits / tank | 0.62 ± 0.54 | **1.69 ± 1.43** | 4.95 ± 0.96 | **6.28 ± 1.54** |
| | kills / tank | 0.03 ± 0.03 | **0.09 ± 0.09** | **0.34 ± 0.09** | 0.30 ± 0.10 |
| | hit / shell | 0.05 ± 0.04 | **0.12 ± 0.09** | 0.27 ± 0.03 | **0.29 ± 0.04** |
| tenue | gun elevation armed (°) | **−0.4 ± 0.8** | −2.0 ± 1.4 | **−0.4 ± 0.5** | −0.8 ± 1.5 |
| | armed gun < −5° | **0.13** | 0.25 | **0.08** | 0.14 |
| balayage | one-direction share | **0.59 ± 0.05** | 0.66 ± 0.04 | **0.58 ± 0.02** | 0.63 ± 0.02 |
| | turret \|command\| median | 0.11 ± 0.03 | 0.17 ± 0.04 | 0.13 ± 0.03 | 0.17 ± 0.03 |

## Worse first

- **Reserve dumped in the first seconds**: 84 % / 94 % of living tanks dry at 10 s vs 32 % / 42 % (beyond both sds,
  both sides); matches end all_dry 7/8 and 8/8; median match 33–65 s vs 111–287 s. Worse on « reste dangereux »
  by the rule, whatever the hits.
- Side 1000: hits/tank 0.62 vs 1.69, hit/shell 0.05 vs 0.12 — lower, within sds.

## Better or equal

- Finds targets more: armed within < 5° 0.34 vs 0.15 at side 1000 (beyond sds), 0.51 vs 0.39 at 500 (within).
- Gun level (−0.4° vs −2.0° / −0.8° armed), sweeps less (one-direction 0.58–0.59 vs 0.63–0.66, beyond sds at 500)
  and turns slower.
- Side 500: kills the player in 7/8 matches (567 5/8), at 4.4 s (5.1 s); kills/tank 0.34 vs 0.30 — within sds.

## Prediction of the developer's verdict

Short dangerous burst then harmless: aims at you quickly and kills you early at side 500, but the whole field is
dry within ≈ 10 s — the « vide sa réserve très vite » of 567 s32, much stronger. Predicted: not better than 567 s32
(reserve), better on « canon bas » and sweep. One seed.

## Lead (not established)

Training episodes stay 24–25 s (CSV, all-dry ends) while 567's lengthened to 64 s by 300 k as it learned to save
shells: 568's train-rule regime still rewards dumping early. Fast evaluator: CSV `dry` and `ep` at the next saves;
a match at a later save once `ep` rises.

## Labels check

Only labelled checkpoint in play: 567 s32 — its reading here (dangerous, kills the player, but dries: dry at 30 s
0.62) agrees with both of the developer's sentences.
