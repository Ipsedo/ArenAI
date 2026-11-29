# train_559_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-11-29 07:59:55 |
| commit at launch | `e18fb09c` — feat(agent): split the ppo_liquid actor into drive and aim liquid cells |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_559_ppo_liquid` on ElMatador |

## Established facts

- Tests the split-liquid-cell Feature (drive cell / aim cell, 128 neurons each); single change vs 558, config identical. Curriculum milestones identical to 558 (index-driven).
- CSV at 376 k (D 850, save_13): α_dir_y ×9 vs 558 at equal index (throttle entropy below target earlier), miss +9-11 m from D 600, hit/kill/fire within noise; 558's trigger-collapse window (s14→s21) not reached. See `analysis.md`.
- Probe s13 (`probes/save_13.md`): throttle collapse not prevented — σ dir_y 0.073 on 558's trajectory, μ dir_y ≈ 0 (557: σ 0.27, μ +0.08); interference inside the actor cell ruled out as its cause. Trigger less selective than 558 s14 (p_off 0.04 vs 0.01-0.02, p_al 0.37-0.40 vs 0.56-0.63), turret < 5° slightly better.
