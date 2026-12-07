# train_570_ppo_liquid — CSV analysis at 985 k (running)

- Agent ppo_liquid, ElMatador, launched 2026-12-06 15:14, last row 2026-12-07 18:55, index 985 k (save_36), 35.6 k steps/h, 32 tanks.
- Effective commit `37d5f521` (high confidence: clean tree at launch, config `aim_shaping_scale` 1 = default). The binary was rebuilt at 23:01 during the run (later commits: CI, format, a test, game presets, MSVC type fix); the running process keeps the launch image.
- Curriculum: bin 1 opened 163.6 k, bin 2 352.4 k, bin 3 616.7 k, bin 4 closed at 985 k (567: 105 / 376 / 854 k; 568: 135 / 225 / 448 k).

## CSV reading 516 → 985 k

Breaks (cross_windows at 617 k, 730 k, 840 k; 15 k windows):
- ≈ 600 k: teacher leaves bin 0 for bin 2 (p_bin_2 0.63 at 602–617 k), hit 0.39 → 0.31, kill/ep 18 → 11 (side 325 → 490).
- 617–690 k: bin 3 opens ⟹ uniform 0.25 over bins 0–3 for ≈ 70 k (plateau window); hit 0.29–0.33, kill/ep 10–13, miss 20 m. Single-row ev −34 at 640 k (fire 0.06 on that row) — isolated, next rows 0.8.
- 680–870 k: `alpha_canon_y` leaves its floor (1.0e-4 → 3.4e-4 at 860 k, then 2.5e-4 at 985 k); first α off its floor since ≈ 200 k, on gun elevation only (`alpha_canon_x` 1.1e-4). Co-moves with Hc −0.61 → −0.80 (700–775 k) and miss 20.5 → 25.0 m (730–760 k); skip 0.014 → 0.077 (775–825 k, mild KL regime, recedes to 0.025 at 900 k).
- 825–870 k: episodes 85 → 163 s with fire 0.38 → 0.24 (567-like shell saving), then back to 104 s at 975 k.
- 870–985 k: hit 0.39–0.40 (870–915 k) dips to 0.35 (945 k) and returns to 0.395; miss 22.4 → 27.3 m (900 → 985 k, sd 0.2–0.6) while p_bin_3 rises 0.26 → 0.38; mean side does not grow (478 → 451, sd 150) ⟹ cause of the miss rise undecided.

Equal index, 900–985 k (both runs have bins 0–3 open, similar mean side):

| run | hit | kill/ep | miss (m) | ep (s) | fire | dry | side | skip | Hc | α canon_y |
|---|---|---|---|---|---|---|---|---|---|---|
| 567 | 0.349 | 14.4 | 25.4 | 116 | 0.27 | 0.77 | 529 | 0.030 | −0.88 | 1.1e-4 |
| 570 | **0.383** | **17.0** | **25.0** | 133 | 0.32 | **0.69** | 516 | 0.028 | −0.80 | 2.6e-4 |

Rows with side 440–520 only (finer equal-side check): 570 hit 0.354 / 0.325 / 0.372 at 300–600 / 600–800 / 800–985 k vs 567 0.368 / 0.386 / 0.352 — no consistent lead; the equal-index lead above is within the per-side noise.

## Diagnosis at 985 k
- Established: bin 3 opened at 617 k, 237 k before 567 (854 k), 169 k after 568 (448 k); bin 4 closed.
- Established: gun-elevation entropy pressure — `alpha_canon_y` ×3.4 off its floor from ≈ 680 k ⟹ σ canon_y fell under its target; only dim where α moved. Lineage memory: « canon bas » (567 s15–s25, 561 s30) came with elevation drift. Not readable from the CSV whether μ elevation drifts: needs a probe.
- Within noise: train hit / kill vs 567 at equal index and side.
- Undecided: miss +5 m over 900–985 k — larger bins (p_bin_3 ↑) or elevation σ shrink. Game s19 is the best save judged so far (≥ 567 s32 predicted); nothing in the CSV says later saves are better (train rules only).

## Options / markers (no decision)
- Probe s36 side 500 vs s19: gun elevation mean / σ canon_y, turret<5°, emptied reserve. Prediction if elevation collapses toward « canon bas »: armed elevation < −3° and σ canon_y < s19's; if not, elevation ≈ s19 (level).
- Game match s36 (or s33) vs s19, sides 1000 / 500: only instrument for « better than s19 ». Prediction if the 870–915 k hit plateau transfers: side 500 kills/tank > 0.39; if the miss rise reflects aim, ≤ s19.
- CSV: bin 4 opening; whether `alpha_canon_y` keeps falling back to floor (2.4e-4 at 985 k) and miss returns to ≈ 22 m.

---

# Earlier reading at 516 k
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
