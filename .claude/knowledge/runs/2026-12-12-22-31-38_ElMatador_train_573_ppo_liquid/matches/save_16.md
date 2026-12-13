# train_573 save_16 — game match, sides 500 / 1000, 8 matches each, seeds 0–7 (2026-12-13 12:06–12:27)

Binary `build/arenai_agent_match` (same validity as the probe note). References: 571 s48 (protocol reference), 570 s19 (≈ equal index), 570 s36. GPU shared with the 573 training.

| side 500 | 573 s16 | 571 s48 | 570 s19 | 570 s36 |
|---|---|---|---|---|
| armed within 5° of a target ↑ | 0.15 ± 0.07 | 0.20 | **0.33** | 0.25 |
| alive dry at 10 s ↓ | **0.12 ± 0.11** | 0.30 | 0.31 | 0.17 |
| alive dry at 30 s ↓ | **0.28 ± 0.18** | 0.58 | 0.61 | 0.51 |
| time alive dry ↓ | **0.47 ± 0.11** | 0.71 | 0.68 | 0.66 |
| hits / tank ↑ | 6.70 | 6.19 | 6.76 | **7.27** |
| kills / tank ↑ | **0.50 ± 0.12** | 0.48 | 0.39 | 0.42 |
| hit / shell ↑ | **0.38 ± 0.05** | 0.32 | 0.32 | 0.33 |
| tanks without a hit ↓ | 0.52 ± 0.11 | 0.47 | **0.34** | **0.34** |
| armed gun < −5° ↓ | **0.05** | 0.06 | 0.12 | 0.12 |

Side 1000: dry at 30 s **0.29 ± 0.10** vs 0.44 / 0.43 / 0.40; kills / tank 0.12 vs **0.16** / 0.09 / 0.07 (within sds); first target 2.49 ± 1.02 s vs **1.43** (571 s48); tanks without a hit 0.81 ≈ 0.82–0.84.

- Worse first: finds targets less at side 500 (armed within 5° 0.15 vs 0.33 for 570 s19, beyond both sds; tanks without a hit 0.52 vs 0.34) and acquires the first target later at side 1000 than 571 s48.
- Better beyond sds: stays dangerous longer — dry at 30 s halved at side 500 (0.28 vs 0.51–0.61) and lower at side 1000 (0.29 vs 0.40–0.44); no match ends `all_dry`.
- Within sds: kills / tank, hit / shell, player impacts.
- Prediction (one seed, s16 vs later saves of other runs): not worse than 571 s48 / 570 s36 overall — the opening dump is reduced, combat equal, target finding weaker; the protocol rule (save_48) is not read here.
- Labels check: no labelled checkpoint in these columns.
