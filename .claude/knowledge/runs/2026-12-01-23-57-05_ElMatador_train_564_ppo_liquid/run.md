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
