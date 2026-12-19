# Start signal at the game's sides, and six ideas to reach them (2026-12-19)

Code `f983b816` (run 580's, spawn curriculum restored). Probe shot exports (`*_shots.csv`, not `det`,
not `fw100`) of runs 580, 581, 582; CSV of 580. Hit/shell = `group_hits / group_size` per band of
`fire_best_distance` (distance of the best-laid enemy at the shot).

## Where the start signal lives

| save, side | shells < 60 m (share) | hit/shell < 60 m | 60–100 | 100–150 | 150–300 |
|---|---|---|---|---|---|
| 580 s0, 290 | 273 (0.24) | 0.165 | 0.043 | 0.056 | 0.021 |
| 582 s0, 550 | 18 (0.02) | 0.111 | 0.007 | 0.011 | 0.009 |
| 582 s0, 1000 | 0 | — | — | 0.016 | 0.007 |

An untrained policy's hits come from shells under 60 m. At the game's sides the spaced spawn
($d_{min} = 0.6\,\text{side}/\sqrt{N}$, 32 tanks: 58 m at 550, 106 m at 1000) leaves almost none.

## The ideas (idea-scout, round 5) against existing data

| idea | refuting measurement | result |
|---|---|---|
| 1 close pairs scattered over the game square | start signal not under 60 m | stands: table above |
| 2 discount horizon shorter than an approach | $H = \Delta t/(1-\gamma)$ vs 300 m / 19.5 m/s | refuted: $H$ = 50 s ≥ 15 s |
| 3 nearest enemy out of frame | 582 hit/shell with the gun within 2° at 150–300 m ≥ 0.05 | refuted as the barrier: 0.069 (291 shells), 0.013 at 300–600 m; within 2° at 60–100 m 0.51 |
| 4 aim potential | — | already in the code ($c$ = 1, trained in 577–583) |
| 5 density curriculum, side fixed | hit/shell at equal distance equal across sides | stands: 580 s11 / s12 at 150–300 m, side 550 0.122 / 0.153 vs side 1000 0.014 / 0.078 |
| 6 frontier on a schedule | lag of the opening after the bin's plateau < 20 % of its time | bin 0: plateau ≈ 60 k, opened 95 k (37 %); bin 1: hit still rising 0.29 → 0.39 to ≈ 400 k, opened bin 2 at 474 k; the teacher keeps 0.2–0.7 of episodes in bin 0: mean side ≤ 425 m at 700 k |

## Idea 5 kept: tank count descending on the game's side (2026-12-19)

Developer's choices: side 500 m fixed, tank count descending in levels by 580's opening rule (no
mixing, no return), ending at 16.

Render bench (`arenai_agent_render_bench`, 60 / 30 steps), simulation per tank and step:
32 tanks 0.60 ms (RSS 1.5 GiB), 64 0.84 ms (2.2), 96 1.13 ms (3.5), 192 1.84 ms (8.8). 580's start
density (32 tanks on 290 m) needs 95 tanks at 500 m, 380 at 1000 m (out of reach).

Premise probe, 580 save_0 (untrained) copied with `nb_tanks` 96, side 500, 4 episodes
(scratch run folder, not in `outputs/`):

| world | shells | hit/shell | hits per tank-episode | shells < 60 m | hit/shell < 60 m |
|---|---|---|---|---|---|
| 32 tanks, side 290 (580 s0) | 1141 | 0.067 | 0.602 | 0.24 | 0.165 |
| 96 tanks, side 500 | 3551 | 0.070 | 0.646 | 0.15 | 0.100 |
| 32 tanks, side 550 (582 s0) | 1034 | 0.010 | 0.078 | 0.02 | 0.111 |

96 tanks on the game's side give the untrained policy 580's start signal (8× 582's). One seed, 4
episodes each.

Dropped by the developer the same day, before any training: the render cost of the first level
(96 tanks, 108 ms per environment step against 19 ms at 32) judged too long. Range duels taken up
in another session.

## Range duels: start signal at 30–60 m (2026-12-19)

Code `4acf9355` (range duels: 16 pairs on a 1 km grid, bands opened by 580's rule, band 30–60 m
alone open at start). Fresh `ppo_liquid` training in the scratchpad, 30 episodes, default
options; CSV `hit` (hit/shell, window 16 episodes), same instrument as 580 / 582 at equal index.

| index | duel 30–60 m | 580 (side ≈ 290) | 582 (side 550–1000) |
|---|---|---|---|
| 899 | 0.0048 | 0.039 | 0.0099 |
| 1798 | 0.0069 | 0.038 | 0.0059 |
| 2697 | 0.0063 | 0.042 | 0.0057 |
| 3596 | 0.0047 | 0.057 | 0.0037 |

The duel's random-policy hit/shell sits at 582's floor, 6–12× under 580's: refuted, the premise
that a near opponent alone carries 580's start signal. 580's start hits come from the density of
near targets, not from the distance to one. Duel episodes: 13 s (580: 6–7 s), dry 0.76, miss
distance 42–43 m. Throughput 3596 index in 650 s with start-up, ≈ 20 k index/h. One seed, 30
episodes, a few network updates inside.
