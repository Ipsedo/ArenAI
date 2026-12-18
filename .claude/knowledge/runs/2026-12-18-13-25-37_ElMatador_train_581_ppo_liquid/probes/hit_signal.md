# Hit signal at the start: run 581's world against run 580's

Question: does 581 receive almost no hit signal at the start, where 580 received one? Prediction if true: hits per
tank-episode of the random policy (save_0) well below 580's, and no growth by the early saves; if false: comparable.

Probes, binary `build/arenai_agent/arenai_agent_probe` at `c22cd3d0` (no inference diff with 580's code; 581 with
`--force`, the diff being the curriculum counter), stochastic, 4 episodes, each run's `config.json` (580: 32 tanks;
581: 16 tanks), 2026-12-18 ≈ 16:00, GPU shared with run 581. 580 probed at side 290, the mean side of its 0–40 k rows.
Counts from `<export>_rewards.csv` (`hits`) and `_shots.csv`.

| export | tank-episodes | shells | landed | hits / tank-episode | tank-episodes with ≥ 1 hit | hit / landed | nearest enemy, median m |
|---|---|---|---|---|---|---|---|
| 580 save_0, side 290 | 128 | 1411 | 1069 | 0.539 | 0.219 | 0.065 | 36 |
| 580 save_1 (27 k), side 290 | 128 | 2408 | 2271 | 4.703 | 0.555 | 0.265 | 38 |
| 581 save_0, side 550 | 64 | 644 | 479 | 0.031 | 0.031 | 0.004 | 111 |
| 581 save_0, side 1000 | 64 | 642 | 446 | 0.016 | 0.016 | 0.002 | 196 |
| 581 save_1 (27 k), side 550 | 64 | 640 | 151 | 0 | 0 | 0 | 97 |
| 581 save_1 (27 k), side 1000 | 64 | 640 | 168 | 0 | 0 | 0 | 183 |
| 581 save_3 (81 k), side 550 | 64 | 640 | 122 | 0 | 0 | 0 | 104 |
| 581 save_3 (81 k), side 1000 | 64 | 642 | 121 | 0.016 | 0.016 | 0.008 | 186 |

Verdict: prediction confirmed. The random policy hits 17–34× less often per tank-episode in 581's world than in
580's (0.016–0.031 against 0.539); the nearest enemy is 3–5× farther. 580 multiplies its hits by 9 by save_1; 581
loses them (0 at save_1, 1 hit in 128 tank-episodes at save_3) while its landed shells fall 446–479 → 121–122.
Confound: tank count and side differ together between the two worlds; this does not say which one acts.
