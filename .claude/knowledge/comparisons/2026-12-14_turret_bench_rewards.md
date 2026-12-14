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

## Virtual shell every decision (developer's idea, 2026-12-14)

Reward: r_t = w R(m_t) + sum of R(d) of landed shells + kill, m_t = distance x tan|yaw_t| (a virtual shell every
decision weighted w, a fired one weighted 1); `bellpot` = 574 (bell + 3 (gamma phi' - phi), phi = exp(-m^2/8)).
Export `outputs/turret_bench/2026-12-14_virtual_shell.json`, same seeds and budget as the series above.
Rule stated before the run: retained iff turned and within 1 deg >= bell and hits/ep > bell (rate 3.33, heading
0.81) beyond the seed spread; aiming without more hits ⟹ discarded.

| command reward | turned_3s ↑ | within_1deg ↑ | hits/ep ↑ |
|---|---|---|---|
| rate simbell 0.01 | 0.626 ± 0.063 | 0.279 ± 0.022 | **2.05 ± 0.73** |
| rate simbell 0.03 | 0.696 ± 0.068 | 0.332 ± 0.008 | 0.18 |
| rate simbell 0.1 | 0.687 ± 0.068 | **0.352 ± 0.010** | 0 |
| rate simbell nokill 0.03 | **0.781 ± 0.056** | 0.342 ± 0.012 | 0.13 |
| rate bellpot (574) | 0.657 ± 0.049 | 0.318 ± 0.009 | 0.12 |
| heading simbell 0.01 | 0.790 ± 0.045 | 0.294 ± 0.011 | **1.51 ± 0.64** |
| heading simbell 0.03 | 0.902 ± 0.017 | 0.314 ± 0.006 | 0 |
| heading simbell 0.1 | 0.848 ± 0.047 | **0.324 ± 0.008** | 0 |
| heading simbell nokill 0.03 | **0.903 ± 0.027** | 0.301 ± 0.008 | 0 |
| heading bellpot (574) | 0.865 ± 0.029 | 0.290 ± 0.010 | 0 |

Verdict: **discarded** by the stated rule. Aiming is learned (rate within 1 deg 0.28-0.35 vs bell 0.20), firing
collapses as w grows: deterministic hits fall to 0 from w = 0.03 (rate) and w = 0.03 (heading). w = 0.01: rate 2.05
< bell 3.33, heading 1.51 vs 0.81, both within the seed spread.
**Instrument gap**: the bench's 574 replica (`bellpot`) stops firing (0.12 / 0 hits per episode deterministic) while
574 fires and dumps in game matches (deterministic too): the bench does not reproduce the game's firing. Its fire
verdicts do not transfer until this gap is explained (p_fire level under the deterministic threshold not exported).

## Bench v2: crowd and game agent (2026-12-14) — calibration failed on the dump

Why v1 stopped firing under 574's reward (code of c0b7920c read): (1) one target, while 574's shell bell pays the
passing distance to the tank nearest the shell — 574 save_11 side 500 shots export: 79 % of shots >= 20 deg off the
nearest tank, but 29 % within 2 deg (44 % within 5 deg) of another tank; 8.9 tanks within 250 m (q10 4, q90 14);
(2) the aim shaping is added to the advantage after the GAE (`aim_shaping_scale` 3), not to the reward; (3) learned
entropy alphas (gun target -1, fire Bernoulli 0.01); (4) fire cooldown 1/6 s masked as can_fire. All four reproduced.
Readings with "off-axis = >= 20 deg from the nearest tank" counted shots aimed at another tank as off-axis.
Oracle (servo on the tank closest to the gun line, fire < 1 deg): turned 0.94, within 1 deg 0.82, 6.7 hits/ep.

Calibration (rate, 5 seeds, `outputs/turret_bench/2026-12-14_crowd_calibration.json`), rule stated before: faithful
iff fires (det. hits > 0 in >= 4/5 seeds) and dumps (sampled emptied by 10 s >= 0.30).

| reward | turned ↑ | within 1 deg ↑ | det. hits/ep ↑ | sampled hits/ep ↑ | sampled off share ↓ | sampled emptied 10 s |
|---|---|---|---|---|---|---|
| today | 0.41 | 0.065 | **6.10 ± 0.70** | **8.84 ± 1.24** | 0.125 | 0.11 ± 0.03 |
| bellpot (574) | **0.88** | **0.395** | 1.37 ± 0.31 | 5.43 ± 0.24 | **0.092** | 0.03 ± 0.01 |

Verdict: fires in 10/10 seeds (v1 firing gap closed), **dump not reproduced** (0.11 / 0.03 < 0.30) ⟹ calibration
failed, the virtual-shell series was not run. 574's replica aims (within 1 deg 0.40 vs 0.07) and fires at
p_fire < 0.5 (det. 1.4 vs sampled 5.4 hits/ep), as 574 s11 near-aligned p_fire 0.48.
Missing from the bench and candidate for the game's dump: incoming fire and death (a kept shell is worth nothing
to a dead tank), the game's episode end when all tanks are dry.

## Bench v3: incoming fire and death (2026-12-14) — calibration failed again

Measured on 574 save_11 side 500 comp export (8 episodes, 256 lives): incoming hit chance per decision 0.058 (0-5 s),
0.020 (5-10 s), 0.004 (10-20 s), 0.0007 (20-40 s), 0 after; 0.13 health per hit (received -0.13); 35 % of lives
die, median life 380 decisions; incoming rate armed 0.042 vs dry 0.006. Added as an exogenous schedule, received
and death added to every reward as in the game. Calibration (rate, 5 seeds,
`outputs/turret_bench/2026-12-14_death_calibration.json`), same rule:

| reward | within 1 deg ↑ | det. hits/ep ↑ | sampled emptied 10 s |
|---|---|---|---|
| today | 0.095 | **7.07 ± 1.20** | 0.04 ± 0.01 |
| bellpot (574) | **0.420** | 1.49 ± 0.12 | 0.02 ± 0.02 |

Verdict: fires 10/10, **no dump** (0.04 / 0.02 < 0.30) ⟹ calibration failed; the virtual-shell series not run.
Reading: with clean perception (yaw error given), the game's economy, crowd, incoming fire and death, the current
reward and 574's do not learn a dump. The dump needs something the bench lacks — candidates: perception (the game
trigger is not selective: near-aligned p_fire 0.48 vs off-axis 0.21 on 574 s11), opponents learning the same policy
(endogenous incoming fire), training stage (random init fires every other decision), the recurrent policy.
