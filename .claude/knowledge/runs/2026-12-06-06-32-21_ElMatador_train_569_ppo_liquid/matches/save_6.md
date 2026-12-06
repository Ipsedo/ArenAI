# Run 569, save_6 (162 k) — game match vs 568 save_6 (and 568 save_13)

| field | value |
|---|---|
| binary | `build/arenai_agent/arenai_agent_match` at `095064fa`, no inference diff vs `d60512c7` / `801b4d17` |
| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game economy; 2026-12-06 11:54–11:57, GPU shared with training 569 |
| reference | 568 s6 (equal index, single code variable, one seed each); 568 s13 shown as the lineage's best recent save |

Side 500 (side 1000 in brackets), mean ± match sd:

| criterion | 569 s6 | 568 s6 | 568 s13 |
|---|---|---|---|
| match length (s) | 11.6 ± 5.1 (11.1) | 10.2 ± 3.5 (12.6) | **78 ± 102 (103)** |
| all_dry end | 8/8 (8/8) | 8/8 (8/8) | **7/8 (7/8)** |
| alive dry at 10 s | 0.98 (1.00) | 0.93 (0.96) | **0.77 (0.85)** |
| armed < 5° of a target | 0.44 (0.30) | 0.44 (0.31) | **0.48 (0.34)** |
| player killed | 0.38 (0.12) | 0.50 (0.12) | **0.75 (0.38)** |
| kills / tank | 0.13 ± 0.08 (0.02) | 0.19 ± 0.08 (0.01) | **0.36 ± 0.09 (0.05)** |
| hit / shell | 0.14 ± 0.06 (0.02) | 0.17 ± 0.06 (0.01) | **0.29 ± 0.03 (0.07)** |
| shells / tank | 14.2 (10.3) | 14.7 (10.1) | **21.0 (11.3)** |
| gun elevation armed (°) | **−0.3** (−0.8) | −1.3 (−1.2) | −0.5 (**0.5**) |
| turret \|command\| | 0.14 (0.11) | 0.10 (0.09) | **0.20 (0.18)** |

- Worse first: both s6 dump the whole reserve in ≈ 10 s and every match ends all_dry; 569 s6 dry at 10 s 0.98 / 1.00
  vs 0.93 / 0.96 (few tanks alive at 10 s, n 2–4 matches) — same direction as the probe (det. off-axis 0.86 vs 0.65)
  but within match spread; kills 0.13 vs 0.19 at side 500 within sd.
- No criterion separates 569 s6 from 568 s6 beyond sd; gun slightly higher (−0.3° vs −1.3°), turret faster.
- Prediction of the developer's verdict: 569 s6 ≡ 568 s6, both clearly below 568 s13 (dump). Not better. One seed.
- Labels check: no labelled save involved.
