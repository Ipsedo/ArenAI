# 584 save_0 and save_5 (135k) — pre-laid gun in the game's world, side 1000, 16 tanks

2026-12-21 09:31, binary `5cbd5917` plus the then-uncommitted `--prelay_steps`,
`--prelay_offsets`, `--max_steps` options of `probe.cpp` (no inference diff with run code
`4254bcf3`), GPU shared with run 587 training. Premise check of the lead « born laid » (spawn
each tank with its gun on the firing solution of its nearest enemy, in the game's world).

Protocol: run view of 584 with `nb_tanks` 16, side 1000, 32 episodes per checkpoint, stochastic,
shell economy 10 / 2 / 30. For 40 decisions every tank is idle while its canon servoes on its
nearest enemy (chassis origin, flat-fire drop); the policy takes over at decision 40 with a fresh
liquid state. Four arms inside each episode, by tank index modulo 4: yaw offset 0°, 1°, 3° (side
drawn), canon left as spawned (north). Residual at hand-over: |yaw| 0.001° / 1.000° / 3.000°,
pitch + drop 0.003°. Nearest enemy at hand-over p10 / p50 / p90: 156 / 190 / 271 m (s0).
Episodes cut at 190 decisions; they end sooner (median 94) once every reserve is empty.

Rule set before reading: the lead stands if, on the fresh network, the tanks laid at 0° land
their first shell at least 1 time in 5 while 3° and north stay at the floor; it falls under
1 in 20.

« Hit within 1.5 s » = the tank scores at least one hit in the 15 decisions after the hand-over
(the flight of a 375 m shot), from the rewards export: unambiguous, where the shots export
matches landings to shots first-in first-out.

| share of tank-episodes with a hit within 1.5 s | 0° | 1° | 3° | north |
|---|---|---|---|---|
| s0, all tanks (n 123 / 119 / 125 / 120) | 0.211 ± 0.037 | 0.185 ± 0.036 | 0.016 ± 0.011 | 0.000 |
| s0, tanks that fire at the hand-over (n 65 / 55 / 70 / 65) | 0.385 | 0.345 | 0.029 | 0.000 |
| s0, tanks that do not | 0.017 | 0.047 | 0.000 | 0.000 |
| s5, all tanks (n 128 / 125 / 124 / 124) | 0.273 ± 0.039 | 0.288 ± 0.041 | 0.024 ± 0.014 | 0.008 |
| s5, tanks that fire at the hand-over (n 69 / 73 / 65 / 66) | 0.493 | 0.493 | 0.046 | 0.000 |

| | 0° | 1° | 3° | north |
|---|---|---|---|---|
| s0 hits per tank-episode | 0.228 | 0.210 | 0.040 | 0.008 |
| s0 hit per shell | 0.022 | 0.020 | 0.004 | 0.0008 |
| s0 shells fired by 3 s | 9.7 | 9.7 | 9.5 | 9.5 |
| s5 hits per tank-episode | 0.328 | 0.320 | 0.048 | 0.016 |
| s5 shells fired by 3 s | 9.5 | 9.6 | 9.3 | 9.2 |

Shots at the hand-over, arms 0° and 1° pooled, hit within 1.5 s by distance of the nearest enemy
(s0 / s5): under 175 m 0.47 / 0.55 (n 47 / 49); 175–200 m 0.38 / 0.59 (24 / 53); 200–250 m
0.34 / 0.25 (35 / 24); beyond 250 m 0.07 / 0.38 (14 / 16).

Share of 0° tanks still within 3° of their nearest enemy 0.1 / 0.5 / 1 / 2 s after the hand-over:
s0 0.70 / 0.24 / 0.17 / 0.12; s5 0.58 / 0.10 / 0.05 / 0.03. Median |yaw| after 1 s: s0 9.5°,
s5 30°.

Verdict by the rule: the lead stands. On the fresh network a gun laid at 0° or 1° gives 0.21 and
0.19 of tanks a hit within 1.5 s (0.39 and 0.35 when the shell leaves at the hand-over), against
0.016 at 3° and none from the north-facing spawn; hits per tank-episode 0.23 / 0.21 against 0.008
(580's start world at side 290: 0.539; 582 s0 at side 1000: 0.016).

Established beside the rule:

- 1° is not distinguishable from 0° at 150–250 m; the contrast a trigger can learn from lies
  between 1° and 3°.
- A shell leaving a gun laid within 0.001° hits 0.39 (s0) to 0.49 (s5) of the time. The cause of
  the misses is not separated here (line blocked by relief or decor, elevation on a target at
  another height, target motion); the nearest enemy is not a clear-line enemy.
- The trained checkpoint does not keep the lay it is given: after 1 s its gun is 30° off (fresh
  network 9.5°), and it fires 9.5 shells by 3 s in every arm. A training started from it would
  start from a policy that leaves the target.
- Every arm of both checkpoints has fired its reserve by 3 s: the pre-lay does not touch the dump
  at these checkpoints.

Limits: the lay is reached by a 4 s idle phase, not by a spawn state; one spawn seed stream; 32
episodes; nothing here says what a training from laid spawns learns.

Exports: `outputs/train_584_ppo_liquid/probes/save_{0,5}_side1000_prelaid{,_shots,_rewards}.csv`.
