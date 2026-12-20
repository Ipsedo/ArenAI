# train_586 save_8 — game match against 584 save_6 and 586 save_6

| | |
|---|---|
| saves | 586 save_8 (216 k); references 584 save_6 (162 k, 584's last save) and 586 save_6 (162 k), exports of [save_6.md](save_6.md) |
| binary | `build/arenai_agent/arenai_agent_match`, same as the save_6 match (`2b43e645` tree) |
| settings | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy (2 per hit), GPU shared with the training of 586 |
| exports | `outputs/train_586_ppo_liquid/matches/save_8_side{1000,500}*` |

Mean ± sd over 8 matches.

| | 586 s8 1000 | 584 s6 1000 | 586 s6 1000 | 586 s8 500 | 584 s6 500 | 586 s6 500 |
|---|---|---|---|---|---|---|
| alive dry at 10 s ↓ | 0.93 ± 0.05 | **0.64 ± 0.14** | 0.66 ± 0.15 | 0.89 ± 0.07 | 0.77 ± 0.11 | **0.66 ± 0.09** |
| matches ending all dry ↓ | 1.00 | 0.75 | **0.38** | 1.00 | **0.75** | 1.00 |
| match duration s ↑ | 36 ± 9 | 159 ± 101 | **212 ± 123** | 28 ± 7 | **107 ± 122** | 102 ± 82 |
| armed within < 5° of a target ↑ | 0.18 ± 0.06 | 0.15 ± 0.12 | **0.27 ± 0.17** | **0.34 ± 0.07** | 0.29 ± 0.13 | 0.25 ± 0.10 |
| impacts on the idle player ↑ | 1.6 ± 4.6 | 1.4 ± 3.9 | **6.0 ± 9.5** | 6.8 ± 9.4 | 3.3 ± 5.6 | **7.4 ± 10.7** |
| hits / tank ↑ | 0.24 ± 0.29 | 0.30 ± 0.44 | **0.50 ± 0.58** | 2.11 ± 0.79 | 2.27 ± 0.68 | **3.46 ± 1.27** |
| kills / tank ↑ | 0.01 ± 0.02 | **0.02 ± 0.03** | **0.02 ± 0.05** | 0.07 ± 0.06 | 0.14 ± 0.06 | **0.16 ± 0.09** |
| hit / shell ↑ | 0.02 ± 0.03 | 0.03 ± 0.04 | **0.04 ± 0.05** | 0.15 ± 0.04 | 0.16 ± 0.04 | **0.20 ± 0.05** |
| shells fired / tank | 10.4 | 10.4 | 10.6 | 14.1 | 14.0 | 16.6 |
| tanks without a hit ↓ | 0.95 | 0.96 | **0.91** | 0.65 | 0.66 | **0.62** |
| armed gun < −5° ↓ | 0.05 ± 0.08 | 0.14 ± 0.13 | **0.02 ± 0.02** | **0.04 ± 0.04** | 0.09 ± 0.06 | 0.07 ± 0.09 |
| turret \|command\| median | 0.18 | 0.06 | 0.12 | 0.27 | 0.06 | 0.20 |

## Verdict

- Worse, beyond both sds: living tanks dry at 10 s at side 1000, 0.93 vs 0.64 (584 s6) and 0.66
  (586 s6); at side 500, 0.89 vs 0.66 (586 s6); kills / tank at 500, 0.07 vs 0.14 (584 s6).
  Every s8 match at both sides ends all dry, in 26–50 s.
- Worse within the sds: vs 584 s6, dry at 10 s at 500 (0.89 vs 0.77, gap ≈ one sd); hits /
  tank and hit / shell below 586 s6 at both sides.
- Better: no gap beyond both sds.
- Train-rule probe vs game: at s8 the probe (3 per hit) shows a later first empty reserve at
  side 290 ([../probes/save_8.md](../probes/save_8.md)); under the game economy (2 per hit,
  deterministic) the tanks fire about 10 shells each and are dry by 10 s. The probe's later empty
  reserve was refill, and refill at 2 per hit does not keep a tank armed.
- Trajectory s6 → s8 at game rules: dry at 10 s 0.66 → 0.93 (1000) and 0.66 → 0.89 (500).
- Prediction: the developer would find 586 s8 worse than 584 s6 — a tank that empties its
  reserve and goes silent within the first seconds. Une graine.
- Labels: no game label on 584 or 586.
