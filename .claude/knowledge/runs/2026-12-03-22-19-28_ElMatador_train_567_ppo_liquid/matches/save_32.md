# train_567_ppo_liquid — game match save_32 vs 567 s25 / s15 and 565 s15, labels check

| | |
|---|---|
| save / index | 567 s32, 864 k; frontier bin 3 (595–794) opened at 854 k (plan E4 match point) |
| binary | `build/arenai_agent/arenai_agent_match` at `579eab76`; vs run code `1d6d7c31` only training-curriculum files differ |
| setup | sides 1000 / 500, 8 matches each, seeds 0–7, deterministic, game economy; GPU shared with training 567; 2026-12-04 22:25–22:43 (18 min, announced ≈ 22) |
| request | the developer, after playing s32 in game (label 2026-12-04 in `game_labels.md`): « oui match sur 32 mais il a l'air de vider sa reserve très vite par contre... » |

## Table (mean ± sd over 8 matches; bold = best beyond the neighbours' sds)

| metric | side | 567 s32 | 567 s25 | 567 s15 | 565 s15 |
|---|---|---|---|---|---|
| armed within < 5° of a target | 1000 | 0.16 ± 0.04 | 0.09 ± 0.02 | 0.16 ± 0.04 | 0.11 ± 0.04 |
| | 500 | **0.35 ± 0.14** | 0.20 ± 0.16 | 0.18 ± 0.03 | 0.17 ± 0.06 |
| alive dry at 10 s | 1000 | 0.33 ± 0.13 | 0.27 ± 0.12 | 0.18 ± 0.07 | 0.14 ± 0.10 |
| | 500 | 0.44 ± 0.11 | 0.30 ± 0.09 | 0.19 ± 0.15 | 0.29 ± 0.11 |
| alive dry at 30 s | 1000 | 0.67 ± 0.10 | 0.47 ± 0.16 | **0.31 ± 0.14** | 0.34 ± 0.19 |
| | 500 | 0.77 ± 0.18 | 0.58 ± 0.10 | 0.49 ± 0.13 | 0.56 ± 0.18 |
| time alive dry | 1000 | 0.80 ± 0.06 | 0.62 ± 0.11 | 0.47 ± 0.15 | 0.58 ± 0.14 |
| | 500 | 0.77 ± 0.11 | 0.70 ± 0.08 | 0.60 ± 0.16 | 0.67 ± 0.12 |
| armed at end / tanks | 1000 | 0.07 ± 0.05 | 0.26 ± 0.11 | **0.34 ± 0.12** | 0.19 ± 0.07 |
| | 500 | 0.03 ± 0.03 | 0.12 ± 0.05 | 0.16 ± 0.09 | 0.07 ± 0.08 |
| player killed | 1000 | 0.50 | 0.38 | 0.25 | 0.25 |
| | 500 | 0.62 | 0.88 | 0.62 | 0.75 |
| player died at (s, n) | 1000 | 8.4 ± 5.7 (4) | 23.6 ± 33.2 (3) | 5.5 ± 1.7 (2) | 14.5 ± 13.1 (2) |
| | 500 | 5.9 ± 1.9 (5) | 35.2 ± 64.0 (7) | 5.4 ± 2.6 (5) | 15.2 ± 15.3 (6) |
| player 1st impact (s, n) | 1000 | 4.3 ± 5.4 (4) | 18.1 ± 26.2 (4) | 2.4 ± 1.6 (3) | 11.7 ± 16.2 (4) |
| | 500 | 2.3 ± 1.8 (7) | 2.9 ± 1.8 (8) | 1.5 ± 0.5 (5) | 11.8 ± 14.8 (6) |
| kills / tank | 1000 | 0.11 ± 0.06 | 0.06 ± 0.09 | 0.09 ± 0.07 | 0.11 ± 0.12 |
| | 500 | 0.38 ± 0.15 | 0.42 ± 0.14 | 0.39 ± 0.13 | 0.39 ± 0.14 |
| hit / shell | 1000 | 0.13 ± 0.05 | 0.11 ± 0.07 | 0.12 ± 0.09 | 0.14 ± 0.11 |
| | 500 | 0.30 ± 0.06 | 0.34 ± 0.02 | 0.34 ± 0.06 | 0.32 ± 0.04 |
| gun elevation armed (°) | 1000 | −2.6 ± 1.4 | −8.3 ± 2.1 | −3.0 ± 1.6 | **+3.3 ± 1.2** |
| | 500 | −1.7 ± 1.2 | −5.7 ± 2.7 | −2.4 ± 2.8 | **+2.8 ± 2.0** |
| armed gun < −5° | 1000 | 0.26 ± 0.11 | 0.66 ± 0.06 | 0.38 ± 0.11 | 0.20 ± 0.09 |
| | 500 | 0.18 ± 0.15 | 0.49 ± 0.20 | 0.32 ± 0.15 | 0.16 ± 0.14 |

## Worse first

- **Dries fastest of the four** (the developer's « vide sa reserve très vite »): alive dry at 30 s 0.67 / 0.77
  vs 565 s15 0.34 / 0.56, time alive dry 0.80 / 0.77, armed at end 0.07 / 0.03; 2 / 4 matches end `all_dry`.
  Beyond sds at side 1000 on dry at 30 s, time dry and armed at end.
- Gun still below 565 (−2.6° / −1.7° vs +3.3° / +2.8°, beyond sds), but share below −5° back to 565's level.
- Combat vs other tanks flat (= the whole trajectory).

## Labels check — the instrument agrees with the s32 label

| label (verbatim gist) | match reading | agrees |
|---|---|---|
| « pas le canon baissé » | armed gun −8.3° (s25) → −2.6° (s32), < −5° share 0.66 → 0.26 ≈ 565 | yes (residual −2° vs +3° not visible to the developer) |
| « vise et touche de loin » | armed within 5° 0.35 vs 0.17–0.20 at side 500 (beyond sds); player dies at 6–8 s vs 15 s (565), small n | yes, directional on the player rows |
| « vide sa reserve très vite » | dry at 30 s / time dry / armed at end worst of four | yes |
| « balaie quasi pas » | not measured in match (sweep only in probe CSVs) | gap |
| « je me fais tuer à chaque fois » | player killed 0.50 / 0.62 vs 0.25 / 0.75, within sds; idle player | weak instrument |

Instrument gaps: (1) player idle — no measure of hitting a moving player; (2) player rows have n ≤ 8, binary
outcomes, sd ≥ mean; (3) no impacts on the player by distance (« de loin »); (4) no sweep in match.

Prediction of the developer's verdict: s32 the most dangerous to the player of 567 for the first 10–30 s
(aims, hits early), then mute (dry). Not better than 565 s15 on staying dangerous. One seed per run.

## Replay with impact distance and sweep (binary `9cfdae6a`, 2026-12-05 00:01–00:37, 36 min as announced)

Exports `outputs/train_{567,565}_ppo_liquid/matches/rec/`. Same seeds, yet outcomes differ from the first play
(565 player killed 0.12 vs 0.25 at 1000): matches are not bit-reproducible on GPU; read within sds.

| metric | side | 567 s32 | 565 s15 |
|---|---|---|---|
| player impacts received | 1000 | 10.8 ± 10.6 | 3.1 ± 7.0 |
| | 500 | 13.1 ± 9.4 | 7.8 ± 8.0 |
| impact distance, per-match median (m, n matches) | 1000 | 69 ± 35 (5) | 54 ± 28 (3) |
| | 500 | 62 ± 46 (7) | 41 ± 39 (5) |
| impact distance pooled p25 / p50 / p90 (m, n impacts) | 1000 | 25 / 60 / 80 (86) | 24 / 25 / 79 (25) |
| | 500 | 24 / 32 / 90 (105) | 14 / 26 / 43 (62) |
| sweep one-direction share | 1000 | 0.66 ± 0.04 | 0.64 ± 0.02 |
| | 500 | 0.63 ± 0.02 | 0.61 ± 0.03 |
| turret \|command\| median | 1000 | 0.17 ± 0.04 | 0.21 ± 0.02 |
| | 500 | 0.17 ± 0.03 | 0.24 ± 0.04 |
| gun elevation armed (°) | 1000 | −2.0 ± 1.4 | **+2.8 ± 1.8** |
| | 500 | −0.8 ± 1.5 | **+4.0 ± 2.2** |
| alive dry at 30 s | 1000 | 0.62 ± 0.05 | **0.32 ± 0.13** |
| | 500 | 0.84 ± 0.10 | **0.53 ± 0.12** |

Reading, labels check continued:
- « touche de loin »: agrees in direction — s32 hits the idle player 1.7–3.5× more and from farther (pooled
  median 60 / 32 m vs 25 / 26 m, p90 at 500 90 vs 43 m); per-match medians within sds (n 3–7 matches).
- « balaie très lentement voir quasi pas »: agrees — no one-way sweep for either (0.61–0.66, vs 562's 0.89–0.92
  in probe), turret command 0.17 vs 0.21–0.24 (slower, at the edge of the sds).
- Gun and reserve rows reproduce the first play.
