# 558 save_11 — aim-mask stage 1 and far alignment

Probe `build/arenai_agent/arenai_agent_probe` (21:43, = `5f3a41fe`), side 1000, 2 episodes, stochastic, CUDA, run
training concurrently on the GPU. `--aim_mask` → `aim_mask_auc.py`; shots CSV, fire_step ≥ 10, aligned = best angle < 3°.

Stage 1 (70 446 frames, 0.495 with a labelled cell):

| bucket m | n+ | AUC | hit@1%FP | hit@0.1%FP |
|---|---|---|---|---|
| 0-60 | 3839 | 0.996 | 0.94 | 0.62 |
| 60-100 | 5460 | 0.994 | 0.90 | 0.64 |
| 100-200 | 12486 | 0.981 | 0.78 | 0.43 |
| 200-400 | 10588 | 0.948 | 0.43 | 0.12 |
| 400-800 | 1815 | 0.881 | 0.11 | 0.02 |

Plan threshold AUC ≥ 0.85 at 100-200 m: passed (bench predicted 0.99/0.98; 200-400 m below bench).

Shots by best-target distance:

| m | n | aligned | hit aligned | hit off-axis | hit | median pitch ° |
|---|---|---|---|---|---|---|
| 0-50 | 448 | 0.13 | 0.89 | 0.39 | 0.45 | 1.1 |
| 50-100 | 930 | 0.35 | 0.50 | 0.15 | 0.27 | 0.4 |
| 100-200 | 1277 | 0.36 | 0.26 | 0.04 | 0.12 | -0.4 |
| 200-400 | 1230 | 0.21 | 0.06 | 0.01 | 0.02 | -1.1 |
| 400-800 | 1702 | 0.26 | 0.12 | 0.04 | 0.06 | -1.1 |

vs 557 s14 side 1000 (378 k, D 850, later index): aligned 100-200 m **0.36 vs 0.15** (plan ≥ 0.30: passed), hit
100-200 m 0.12 vs 0.01-0.03. Index mismatch favours 557. Gun not held low (median pitch ≈ 0). Turret-stop metric
not measured.
