# train_586 save_6 — game match against 584 save_6

| | |
|---|---|
| saves | 586 save_6 vs 584 save_6, index ≈ 162 k, one seed per run |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-20 09:28 from the `2b43e645` tree; model, core and agent code identical to 584's |
| settings | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, GPU shared with the training of 586 |
| exports | `outputs/train_{586,584}_ppo_liquid/matches/save_6_side{1000,500}*` |

Mean ± sd over 8 matches.

| | 586 1000 | 584 1000 | 586 500 | 584 500 |
|---|---|---|---|---|
| armed within < 5° of a target ↑ | **0.27 ± 0.17** | 0.15 ± 0.12 | 0.25 ± 0.10 | **0.29 ± 0.13** |
| alive dry at 10 s ↓ | 0.66 ± 0.15 | **0.64 ± 0.14** | **0.66 ± 0.09** | 0.77 ± 0.11 |
| alive dry at 30 s ↓ | **0.78 ± 0.10** | 0.83 ± 0.05 | 0.88 ± 0.09 | **0.86 ± 0.07** |
| matches ending all dry ↓ | **0.38** | 0.75 | 1.00 | **0.75** |
| impacts on the idle player ↑ | **6.0 ± 9.5** | 1.4 ± 3.9 | **7.4 ± 10.7** | 3.3 ± 5.6 |
| hits / tank ↑ | **0.50 ± 0.58** | 0.30 ± 0.44 | **3.46 ± 1.27** | 2.27 ± 0.68 |
| hit / shell ↑ | **0.04 ± 0.05** | 0.03 ± 0.04 | **0.20 ± 0.05** | 0.16 ± 0.04 |
| tanks without a hit ↓ | **0.91** | 0.96 | **0.62** | 0.66 |
| armed gun < −5° ↓ | **0.02 ± 0.02** | 0.14 ± 0.13 | **0.07 ± 0.09** | 0.09 ± 0.06 |
| turret \|command\| median | 0.12 ± 0.02 | 0.06 ± 0.01 | 0.20 ± 0.03 | 0.06 ± 0.01 |

## Verdict

- Worse than the reference: no criterion beyond the sd of both columns; at side 500 every 586
  match ends all dry (8 / 8 vs 6 / 8).
- Better: no gap beyond both sds either; the leaning is to 586 (hits / tank 3.46 vs 2.27 at 500,
  time on target 0.27 vs 0.15 and gun held up at 1000).
- Beyond the sds: the turret turns 2–3× faster (median command 0.12 / 0.20 vs 0.06).
- Both lose at side 1000 (0.91–0.96 of tanks without a hit, dry at 30 s ≈ 0.8).
- Prediction: the developer would not tell 586 s6 from 584 s6 in game. Une graine.
- Labels: no game label on 584 or 586.
