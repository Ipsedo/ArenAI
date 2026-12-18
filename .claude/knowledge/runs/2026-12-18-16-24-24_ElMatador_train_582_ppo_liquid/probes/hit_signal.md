# Hit signal at the start: run 582's world (32 tanks) against 581's (16 tanks)

Question: is 582's higher CSV hit (≈ 3× 581's) target density alone, or learning? Prediction if density: save_0
(random policy) hits about as often as the CSV level and save_1 no more than save_0; if learning: save_1 above save_0.

Probes, binary `build/arenai_agent/arenai_agent_probe` at `882d21b7` (no inference diff with 582's `952d78a9`),
stochastic, 4 episodes, 582's `config.json` (32 tanks, run shell economy), 2026-12-18 17:52, GPU shared with run 582.
Counts from `<export>_rewards.csv` (`hits`) and `_shots.csv`. 581 rows from `../../2026-12-18-13-25-37_ElMatador_train_581_ppo_liquid/probes/hit_signal.md`.

| export | tank-episodes | landed | hits | hits / tank-episode | tank-episodes with ≥ 1 hit | hit / landed |
|---|---|---|---|---|---|---|
| 582 save_0, side 550 | 128 | 926 | 9 | 0.070 | 0.062 | 0.0097 |
| 582 save_0, side 1000 | 128 | 1008 | 4 | 0.031 | 0.031 | 0.0040 |
| 582 save_1 (27 k), side 550 | 128 | 960 | 16 | 0.125 | 0.109 | 0.0167 |
| 582 save_1 (27 k), side 1000 | 128 | 955 | 3 | 0.023 | 0.016 | 0.0031 |
| 581 save_0, side 550 | 64 | 479 | 2 | 0.031 | 0.031 | 0.004 |
| 581 save_1 (27 k), side 550 | 64 | 151 | 0 | 0 | 0 | 0 |

Other columns, save_0 → save_1: reserve emptied in every tank-episode, first empty at 2.8 s; median life 5.5 s;
σ canon 0.30 → 0.21; armed p_fire 0.50 → 0.51; turret within 5° 0.14 → 0.15 (550), 0.15 → 0.19 (1000).

Verdict: density confirmed. The random policy of 582's world hits 0.0040–0.0097 per landed shell, the CSV level
(0.0054); its hits per tank-episode are 2.3× 581's at side 550, still 8–17× below 580's random floor (0.539).
save_1 against save_0: 16 vs 9 hits at side 550, 3 vs 4 at side 1000 — within Poisson noise (counts under 20).
Unlike 581, save_1 keeps its landed shells (955–960 vs 151–168) and its hits: the signal is not lost by 27 k,
and not yet grown.

## save_2 (54 k), 2026-12-18 19:13, same binary and protocol

| export | tank-episodes | landed | hits | hits / tank-episode | hit / landed |
|---|---|---|---|---|---|
| 582 save_2, side 550 | 128 | 825 | 11 | 0.086 | 0.0133 |
| 582 save_2, side 1000 | 128 | 879 | 1 | 0.008 | 0.0011 |

σ canon 0.30 → 0.21 → 0.16 (save_0 → save_2); armed p_fire 0.50 → 0.56; reserve emptied in every tank-episode by
2.7 s; turret within 5° 0.12 / 0.19. CSV at 54–56 k: hit 0.0070, kill 0, miss 78 m, Hc −0.33 (0.10 at 0–9 k).

Verdict: no learning to hit by 54 k. Hits stay at the random floor on both sides (11 vs 9 at 550, 1 vs 4 at 1000,
within Poisson noise) while the canon σ shrinks by half: the policy narrows without aiming.

## save_3 (81 k), 2026-12-18 20:39, same binary and protocol

| export | tank-episodes | landed | hits | hit / landed | shots < 5° |
|---|---|---|---|---|---|
| 582 save_3, side 550 | 128 | 878 | 34 | 0.0387 | 0.401 |
| 582 save_3, side 1000 | 128 | 877 | 3 | 0.0034 | 0.352 |

Side 550: 34 hits against save_0's 9 on equal exposure (z ≈ 3.8), first growth beyond noise; shots within 5° 0.26–0.28
→ 0.40. Side 1000: 3 against 4, unchanged. Canon σ 0.13 / 0.11; reserve emptied by 2.5–2.6 s; disarmed 0.51 / 0.58.
CSV to 84 k: hit 0.0059–0.0068 flat, first kill at 63–72 k (0.0062), dry 0.52 → 0.67, Hc −0.60.

Verdict: the aim starts to work at side 550 between 54 k and 81 k; nothing at side 1000; the CSV, averaged over sides
500–1000, does not show it yet.

## save_4 (108 k), 2026-12-18 21:54, same binary and protocol

Decision rule written before the probe (developer's chat, 20:45): side 550 hits ≥ 25 ⟹ the save_3 gain holds; then
side 1000 hits > 4 ⟹ far aim starts, else continue and review at save_5.

| export | tank-episodes | landed | hits | hit / landed | shots < 5° |
|---|---|---|---|---|---|
| 582 save_4, side 550 | 128 | 759 | 40 | 0.0527 | 0.426 |
| 582 save_4, side 1000 | 128 | 809 | 3 | 0.0037 | 0.358 |

Canon σ 0.08; disarmed 0.51 / 0.62; reserve emptied by 2.5–2.6 s. CSV to 108 k: hit 0.0066–0.0069, kill 0.0125 at
90–99 k, miss 70 m, Hc −0.94.

Verdict by the rule: near gain holds (40 ≥ 25), far unchanged (3 ≤ 4): continue, review at save_5. Risk: canon σ
0.30 → 0.08 and Hc −0.94 by 108 k.
