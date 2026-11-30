# train_558_ppo_liquid — CSV analysis (in progress, 318 k, D 750)

Launch 2026-11-27 22:09 → last row 2026-11-28 02:22, running, 75 k steps/h, 2.41 M tank-steps/h (32 tanks).
Effective commit `5f3a41fe` (high confidence: clean tree, binary 21:43 = pre-commit build of the same code).

## What this run tests
Aim-mask Feature only vs 557 (`617269ca` lineage): 4-block vision CNN, mask BCE ×1 in actor and critic losses,
trunk reads the vision only through the 3-value spatial softmax. Not confounded.

## CSV at equal D (equal index: curriculum milestones identical)

| D | run | hit | kill | fire | miss m | s | Hc | Hd |
|---|---|---|---|---|---|---|---|---|
| 450 | 557 | **0.170** | **27.1** | 1.71 | 55.1 | 33.3 | -0.47 | 0.57 |
| 450 | 558 | 0.150 | 23.2 | 1.43 | **34.7** | 49.9 | -0.74 | 0.63 |
| 700 | 557 | **0.208** | **24.1** | 0.53 | 61.9 | 41.3 | -0.48 | 0.34 |
| 700 | 558 | 0.173 | 22.8 | 1.21 | **37.4** | 43.1 | -0.80 | 0.45 |
| 750 | 557 | **0.219** | **23.8** | 0.59 | 63.4 | 40.6 | -0.54 | 0.36 |
| 750 | 558 | 0.179 | 23.2 | 1.28 | **39.3** | 43.7 | -0.97 | 0.45 |

- `aim_mask_loss` actor 0.40 → 0.05-0.07, critic 0.11 → 0.02-0.03 at 300 k: mask learned.
- 558 fires 2.2× more than 557 from D 600 on (557's fire collapse at D 600-650, 1.0 → 0.55, absent here), miss −24 m,
  hit −0.03/−0.04. Train kill ≈ (within noise). Hc keeps falling (−0.97 at D 750, α_dir/fire/zoom on 1e-4 floor).

## Probe s11 (see `probes/save_11.md`)
Stage 1 passes; stage 3 alignment proxy passes. Game not measured.

## Options / markers
- `game-match` s11+ vs 557 at equal index (s11) — the only verdict (M7).
- Stage 2 / turret stop (`seen_vs_stop.py`) once the probe features export $s$.
- Watch Hc < −1 and skip rising (0.04 at 318 k); hit at D ≥ 850 vs 557 (0.24-0.25).
