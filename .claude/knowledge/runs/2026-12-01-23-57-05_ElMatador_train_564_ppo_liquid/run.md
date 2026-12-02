# train_564_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-01 23:57:05 |
| commit at launch | `fe4dd322` — docs(plan): drop game-rule training and spaced spawn plan |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_564_ppo_liquid` on ElMatador |

## Established facts

- Changes vs 563, confounded, run declared not comparable by the developer: game shell rule in training (`55078d56`), spaced spawn (`235b7f9a`), `gae_lambda` 0.95 (`1e4321f8`).
- CSV 227 k: every episode ends on the all-dry rule (ep ≈ 30 s vs cap 540 s), dry ≈ 0.7; curriculum near stall (kill ratio 0.44–0.50 vs threshold 0.5; D 300 at 148 k, D 350 at 220 k); hit 0.12 → 0.35 still rising; α at floor since ≈ 180 k, Hc −0.36, kl 0.028, skip 3.5 %. See `analysis.md`.
- Probe s8 (D 300, sides 550 / 1000, out of distribution): reserve dumped in ≈ 4 s on 97–99 % of tank-episodes, disarmed 73–80 % of decisions; trigger selective at 550 (0.63 at 0–2° vs 0.31 ≥ 45°) with a 0.30 off-axis floor, flat at 1000; hit/shell 0.18 / 0.007; turret sweep weaker than 562/563 (one sign 0.65 / 0.79, |μ| 0.34 / 0.48). See `probes/save_8.md`.
- Probe s8 side 300 (in distribution): off-axis trigger floor 0.356 learnt; reserve held through hit refunds (hit/shell 0.37, emptied 0.69, disarmed 0.36) ⟹ the 4 s dump at 550 / 1000 is out of distribution; sweep weakest in distribution (one sign 0.60) and grows with side.
