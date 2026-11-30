# train_561 save_33 — game match

Run 561 (`bff34760`, 557 + hit-probability potential, one seed), save 33 (~891 k, D 1000). Binary
`build/arenai_agent/arenai_agent_match` built at `bff34760`, same code as the run. Sides 1000 / 500, 8 matches, seeds 0-7.
Reference: 561 s21 (best 561 save), 561 s30 (trigger collapse), 557 s14 (557's best).
Context: train CSV fire rose 0.14 → 0.42 from 815 k to 904 k while side fell 824 → 640 (confounded).

## Worse first (side 1000 / side 500, mean ± sd over 8 matches)

| measure | 561 s33 | 561 s30 | 561 s21 | 557 s14 |
|---|---|---|---|---|
| gun elevation armed (°) | −5.5 ± 3.8 / −4.5 ± 2.0 | −24.1 / −25.7 | **+4.0 ± 1.5 / +3.6 ± 1.6** | −8.3 / −11.1 |
| armed gun < −5° | 0.49 ± 0.13 / 0.46 ± 0.12 | 0.88 / 0.88 | **0.08 ± 0.03 / 0.10 ± 0.08** | 0.68 / 0.65 |
| kills / tank | 0.20 ± 0.08 / **0.52 ± 0.14** | 0.12 / 0.36 | **0.24 ± 0.13** / 0.46 ± 0.10 | 0.18 / 0.39 |
| hits / tank | **3.52** / **7.11** | 2.20 / 6.04 | 3.41 / 6.29 | 2.07 / 4.77 |
| shells fired / tank | 10.62 ± 2.70 / **17.12 ± 3.68** | 3.55 / 9.23 | **12.25** / 16.38 | 11.02 / 15.67 |
| hit / shell | 0.33 / 0.41 | **0.62 / 0.67** | 0.27 / 0.38 | 0.18 / 0.30 |
| armed < 5° of a target | **0.14** / **0.12** | 0.04 / 0.05 | 0.13 / **0.12** | 0.06 / 0.09 |
| alive dry at 30 s | 0.16 ± 0.14 / 0.16 ± 0.10 | **0.01 / 0.04** | 0.28 ± 0.14 / 0.37 ± 0.18 | 0.30 / 0.47 |
| time alive dry | 0.27 / 0.34 | **0.01 / 0.03** | 0.45 / 0.48 | 0.51 / 0.67 |
| player killed | 0.50 / **0.88** | 0.25 / 0.50 | 0.25 / 0.50 | **0.62** / 0.75 |

- Worse than s21 beyond both sds: gun posture — armed −5 / −4° vs +4°, armed < −5° 0.49 / 0.46 vs 0.08 / 0.10.
  Half-way back to the « canon bas » of 557 s14, not as low as s30.
- Trigger recovered: shells fired / tank back to s21 level (10.6 / 17.1 vs 12.3 / 16.4, within sds); armed on target
  back to s21 (0.14 / 0.12). The s30 collapse was transient.
- Combat ≈ s21: kills/tank 0.20 / 0.52 vs 0.24 / 0.46 and hit/shell 0.33 / 0.41 vs 0.27 / 0.38, all within sds.
  Above 557 s14 on side 500 (kills 0.52 vs 0.39 within sds; hit/shell 0.41 ± 0.04 vs 0.30 ± 0.05 beyond).
- Reserve better than s21: dry at 30 s side 500 0.16 ± 0.10 vs 0.37 ± 0.18 beyond sds; side 1000 within.
- Trajectory s14 → s21 → s30 → s33: up, collapse, recovery — oscillation of the trigger; one save does not judge.

## Prediction

The developer would see 561 s33 fire and kill like s21, keep its reserve a little longer, with the gun held somewhat
low (not the deep « canon bas » of s30). s21 and s33 compete: s21 for posture, s33 for reserve / side-500 kills. One seed.

## Labels check

557 s14 « canon bas »: −8 / −11° armed, consistent with the reading. No label on 561.
