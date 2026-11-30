# train_561 save_14 (and save_11) — game match

Run 561 (`bff34760`: 557's flattened 7-block vision + hit-probability potential; single variable vs 557 = the
potential, one seed). Saves 11 (297 k) and 14 (378 k). Binary `build/arenai_agent/arenai_agent_match` at
`bff34760`/`8469f0c9` (docs-only after), same code as the run. Sides 1000 / 500, 8 matches, seeds 0-7.
Reference (decision rule P10, `docs/decisions.md` 2026-11-30): 557 s11/s14; 558 s14 and 560 shown for context.

## Worse first (side 1000 / side 500, mean over 8 matches; sd in the exports)

| measure | 561 s11 | 561 s14 | 557 s11 | 557 s14 | 558 s14 | 560 s14 |
|---|---|---|---|---|---|---|
| alive dry at 10 s | 0.33 / 0.51 | 0.25 / 0.35 | **0.14 / 0.20** | 0.17 / 0.34 | 0.19 / 0.38 | 0.09 / 0.19 |
| alive dry at 30 s | 0.49 / 0.70 | 0.37 / 0.60 | **0.17 / 0.32** | 0.30 / 0.47 | 0.27 / 0.63 | 0.26 / 0.47 |
| time alive dry | 0.73 / 0.75 | 0.62 / 0.75 | **0.23 / 0.40** | 0.51 / 0.67 | 0.34 / 0.71 | 0.65 / 0.71 |
| hit / shell | 0.15 / 0.26 | 0.18 / 0.29 | 0.23 / **0.34** | 0.18 / 0.30 | **0.24** / 0.32 | 0.09 / 0.17 |
| kills / tank | 0.15 / 0.34 | **0.18** / 0.36 | 0.16 / 0.38 | **0.18 / 0.39** | 0.12 / 0.35 | 0.06 / 0.17 |
| armed < 5° of a target | **0.14 / 0.18** | 0.12 / 0.13 | 0.04 / 0.05 | 0.06 / 0.09 | 0.09 / 0.17 | 0.05 / 0.10 |
| armed gun < −5° | 0.20 / 0.25 | 0.12 / 0.08 | 0.81 / 0.80 | 0.68 / 0.65 | **0.01 / 0.06** | 0.19 / 0.38 |
| gun elevation armed (°) | +0.3 / −1.9 | +3.8 / +3.6 | −15 / −14 | −8 / −11 | +5.6 / +4.5 | +17 / +2 |

- Reste dangereux: s11 dries far sooner than 557 s11 (dry at 30 s 0.49 vs 0.17, beyond both sds; all_dry ends 0/8 and
  6/8). At s14 the gap to 557 s14 is within sds (0.37 ± 0.14 vs 0.30 ± 0.12; 0.60 ± 0.10 vs 0.47 ± 0.18), still
  in the worse direction.
- Combat at s14: equal to 557 s14 (hit/shell 0.18 / 0.29 vs 0.18 / 0.30, kills/tank 0.18 / 0.36 vs 0.18 / 0.39).
  P10 not met at s14 (no gain beyond the sds); s21 decides.
- Gain: « trouve » — armed on target ×2 (side 1000 s14 0.12 ± 0.03 vs 0.06 ± 0.02), first target sooner (1.8 s vs
  3.1 s), gun held level (armed < −5° 0.12 vs 0.68): the « canon bas » of 557 s14 is gone, without the aim mask.
- vs 560 (vision is the only difference): better on every combat row at s14, beyond sds — the spatial-softmax
  vision was the 560 failure.

## Prediction

The developer would see 561 s14 aim at targets with a level gun (unlike 557 s14 « canon bas ») and kill as much as
557 s14, but empty its reserve a little sooner. Not yet « meilleur » by P10; s21 decides.

## Labels check

557 s14 labelled « tourne de la tourelle le canon bas et ne vise que de près des fois »: matches read gun armed −8 /
−11°, armed < −5° 0.68 — consistent.
