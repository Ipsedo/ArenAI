# Turret bench: 6 whole rewards x 2 gun commands (2026-12-14)

Instrument: `.claude/skills/rl-hypothesis/scripts/turret_bench.py` (one target, game turret 180 deg/s, cubic
response, 10 Hz, game shell economy 10 / +2 per hit / max 30, hit table measured on 571; PPO MLP 64-64, CPU).
Export: `outputs/turret_bench/2026-12-14_series.json`. 5 seeds x 400 updates per cell, deterministic evaluation.
Known answer: oracle turned_3s 0.706, within_1deg 0.575, hits/episode 12.25, emptied_10s 0.797 (fires at will).
Calibration (rate/today, 3 seeds): 2.52 hits/episode > 1.75 untrained ⟹ passed.

Rule stated before the run: a reward is retained iff turned_3s up, within_1deg up and emptied_10s down vs
rate/today beyond the seed spread.

| command reward | turned_3s ↑ | within_1deg ↑ | hit/shell ↑ | hits/ep ↑ | emptied_10s ↓ |
|---|---|---|---|---|---|
| rate today | 0.113 ± 0.029 | 0.100 ± 0.034 | 0.441 | 2.21 ± 0.42 | 0.013 |
| rate kill | 0.031 | 0.017 | 0.364 | 0.96 | 0.028 |
| rate armed | 0.000 | 0.005 | 0 | 0 | 0 |
| rate economy | 0.025 | 0.012 | 0 | 0 | 0 |
| rate dealt | 0.285 ± 0.077 | 0.147 ± 0.043 | 0.415 | 3.06 ± 0.71 | 0.069 |
| rate bell | 0.407 ± 0.061 | 0.203 ± 0.029 | **0.502** | **3.33 ± 0.63** | 0.062 |
| heading today | 0.096 | 0.044 | 0.346 | 0.74 | 0.022 |
| heading kill | 0.034 | 0.006 | 0.318 | 0.73 | 0.034 |
| heading armed | 0.026 | 0.005 | 0 | 0 | 0 |
| heading economy | 0.008 | 0.002 | 0 | 0 | 0 |
| heading dealt | 0.253 | 0.104 | 0.382 | 1.06 | 0.037 |
| heading bell | **0.820 ± 0.022** | **0.294 ± 0.008** | 0.250 | 0.81 ± 0.44 | 0.028 |

## Verdict

- **Instrument gap**: the bench does not reproduce the reserve dump (rate/today emptied_10s 0.013, game dumps).
  The reserve criterion cannot be decided here; no reward is retained by the stated rule.
- Shell pricing (armed time, economy) ⟹ the policy stops firing: 0 hits in 10/10 seeds. Matches the replays
  (pricing punishes off-axis shots and stops paying aligned ones).
- The kill bonus hurts: kill alone < today < dealt (rate: 0.96 < 2.21 < 3.06 hits/ep; turned 0.03 < 0.11 < 0.29).
- Bell is the only reward that teaches turning and fine lay: rate 0.41 / 0.20 (≈ 3.6x / 2x today), heading
  0.82 turned (above the oracle's 0.71) and 0.29 within 1 deg. Under heading it turns and lays but hits stay
  0.81/ep (hit/shell 0.25): aiming learned, firing not.
- Best hits/ep is 3.3 / 12.25 oracle (27 %): every reward stays far from the known answer at 400 updates;
  undertraining vs reward limit not separated (no learning curve stored).
