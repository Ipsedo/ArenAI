# train_561 save_30 — game match

Run 561 (`bff34760`, 557 + hit-probability potential, one seed), save 30 (~810 k, D 1000). Binary
`build/arenai_agent/arenai_agent_match` built at `bff34760` (later commits: docs, desktop presets), same code as the run.
Sides 1000 / 500, 8 matches, seeds 0-7. Reference: 561 s21 (best 561 save so far), 557 s21 and s14.
Trigger: train CSV shows fire 0.17 vs 557 0.54 at 500-600 k (same D), kill/episode 17.8 vs 24.1 — over-selective
trigger suspected since ~400 k.

## Worse first (side 1000 / side 500, mean ± sd over 8 matches)

| measure | 561 s30 | 561 s21 | 557 s21 | 557 s14 |
|---|---|---|---|---|
| shells fired / tank | 3.55 ± 1.52 / 9.23 ± 3.00 | 12.25 / 16.38 | **13.02 / 17.32** | 11.02 / 15.67 |
| kills / tank | 0.12 ± 0.08 / 0.36 ± 0.11 | **0.24 ± 0.13 / 0.46 ± 0.10** | 0.20 / 0.37 | 0.18 / 0.39 |
| hits / tank | 2.20 / 6.04 | **3.41 / 6.29** | 2.26 / 5.05 | 2.07 / 4.77 |
| armed < 5° of a target | 0.04 ± 0.01 / 0.05 ± 0.01 | **0.13 ± 0.03** / 0.12 ± 0.04 | 0.06 / **0.13** | 0.06 / 0.09 |
| gun elevation armed (°) | −24.1 / −25.7 | **+4.0 / +3.6** | −20.7 / −11.9 | −8.3 / −11.1 |
| armed gun < −5° | 0.88 / 0.88 | **0.08 / 0.10** | 0.80 / 0.68 | 0.68 / 0.65 |
| hit / shell | **0.62 / 0.67** | 0.27 / 0.38 | 0.17 / 0.29 | 0.18 / 0.30 |
| alive dry at 30 s | **0.01 / 0.04** | 0.28 / 0.37 | 0.57 / 0.70 | 0.30 / 0.47 |
| armed at end / tanks | **0.81 / 0.63** | 0.27 / 0.23 | 0.11 / 0.02 | 0.26 / 0.12 |

- Worse than s21 beyond both sds: shells fired / tank ÷3.5 / ÷1.8 (trigger shrinks in game too); armed on target
  ÷3; « canon bas » back (armed −24 / −26°, armed < −5° 0.88 vs 0.08) — the posture of 557 s14 / s21, deeper.
- Kills / tank halve on side 1000 (0.12 vs 0.24) and drop on side 500 (0.36 vs 0.46), both within sds; s30 below
  557 s21 / s14 on side 1000 within sds.
- « Better » rows are the same symptom: hit/shell 0.62 / 0.67 and a full reserve (dry 0.01, 81 % armed at end) come
  from shooting only point-blank / rarely, not from aiming better.
- Mechanism not identified. The potential is aim geometry only (`TrainTankEnvironment::aim_potentials`: hit
  probability of a shell fired now, independent of firing or reserve), so « a missed shot lowers P » is refuted.

## Prediction

The developer would see 561 s30 hold the gun low and almost never fire, close to the « canon bas » of 557 s14: worse
than 561 s21. Trajectory s14 → s21 → s30: up then down; s21 is 561's best save. One seed.

## Labels check

557 s14 « tourne de la tourelle le canon bas et ne vise que de près des fois »: −8 / −11° armed, consistent; s30 reads
deeper on the same axis. No label on 561.
