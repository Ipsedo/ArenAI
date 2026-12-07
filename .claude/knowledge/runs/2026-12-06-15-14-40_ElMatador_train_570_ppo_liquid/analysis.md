# train_570_ppo_liquid — CSV analysis at 516 k (running)

- Agent ppo_liquid, ElMatador, launched 2026-12-06 15:14, last row 2026-12-07 06:46, index 516 k (save_19), 33 k steps/h, 32 tanks.
- Effective commit `37d5f521` (high confidence: clean tree at launch, config `aim_shaping_scale` 1 = default). The binary was rebuilt at 23:01 during the run (later commits: CI, format, a test); the running process keeps the launch image.
- Curriculum: bin 1 opened 163.6 k, bin 2 352.4 k, bin 3 closed at 516 k (567: 105 / 376 / 854 k; 568: 135 / 225 / 448 k).

## What this run tests
568 (`801b4d17`) + `aim_shaping_scale` 100 → 1, single variable (569's change reverted in `66b53bac`). Earlier readings (75 k, 133 k, 253 k), probes s2 / s4 and game s9: see `run.md`.

## CSV reading 253 → 516 k

Phases:
- 253–352 k: frontier at bin 1 (p_bin_1 0.6–0.9), hit 0.33–0.37, kill/ep 13–17, episodes 31 → 40 s, skip 0.02 → 0.07 (mild KL regime, below 568's 0.11–0.15).
- 352–480 k: bin 2 open, uniform 1/3 then teacher on bin 2 (p 0.6–0.7 at 420–450 k, side 420–460): hit 0.32–0.37, miss 21 → 25.7 m, episodes 40 → 58 s, Hd 0.42 → 0.31.
- 480–516 k (break at ≈ 480 k): teacher swings back to bin 0 (p_bin_0 0.29 → 0.70, side 438 → 288–296); hit 0.357 → 0.437, kill/ep 15.4 → 22.1, miss 21.0 → 17.3 m, episodes 58 → 102 s, skip 0.034 → 0.011, Hc −0.39 → −0.49. Fire (0.37–0.73) and dry (0.61–0.70) flat within their large sds. α floored (1e-4) on all dims since ≈ 200 k.

Equal side (bin 0, side ≈ 290): hit 0.34 / kill/ep 15 at 110–160 k vs 0.437 / 22.1 at 510–516 k ⟹ +0.10 hit on the same bin, beyond the window sd (0.002–0.015).

Equal index, 480–516 k (means):

| run | hit | kill/ep | miss (m) | ep (s) | fire | side | skip | bins open |
|---|---|---|---|---|---|---|---|---|
| 567 | 0.349 | 15.9 | 24.0 | 74 | 0.44 | 419 | 0.010 | 0–2 |
| 568 | 0.355 | 15.9 | 29.5 | 26 | 1.25 | 514 | 0.108 | 0–3 |
| 570 | **0.409** | **19.3** | **18.1** | 72 | 0.52 | 306 | 0.014 | 0–2 |

Side differs (306 vs 419 / 514): the equal-index lead of 570 is mostly the teacher's choice of small sides, not comparable.

## Diagnosis
- Established: the 480 k rise of hit / kill and fall of miss co-moves with the teacher returning to bin 0 (side −30 %); the learning-progress rule follows the bin whose hit rises, so the two feed each other — the side shift leads (p_bin_0 rises in 450–465 k, hit in 480–495 k).
- Established: on bin 0 itself hit 0.34 → 0.44 between 150 k and 516 k ⟹ the agent kept improving on small sides.
- Established: episode lengthening (30 → 102 s at the same side) = 567's shell-saving pattern (fire ↓, ep ↑), which slows the episode-counted curriculum; bin 3 still closed (568 opened it at 448 k with 26 s episodes).
- Undecided: whether the bin-0 gain transfers to side 500 / 1000 under game rules (game s9 was below 568 s13 / 567 s32 on side 500 combat). Train rules only — no « meilleur » claim.

## Options / markers
- Game match save_19 (≈ 513 k) vs 570 s9 and 567 s32, sides 1000 / 500: prediction if the bin-0 gain transfers — side 500 kills/tank > 0.23 (s9) and ≥ 0.30 (567 s32), reserve kept (dry at 10 s ≤ 0.37); if not, kills ≈ s9.
- Probe s19 side 500: turret<5° vs s4 (0.51) and 568 s11, trigger selectivity, emptied reserve — explains a game gain or its absence.
- CSV: bin 3 opening index; whether the teacher leaves bin 0 again once its hit slope flattens (hit 0.436–0.440 over the last 6 rows).
