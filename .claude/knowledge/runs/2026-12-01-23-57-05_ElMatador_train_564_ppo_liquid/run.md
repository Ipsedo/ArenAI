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
- Curriculum signal under the game shell rule (CSV 30–245 k, D 250–350, n 241 rows): $\rho$ = kill / 32 follows $\rho \approx 0.45\,h/(1-2h)$ ($h$ = `hit`, r 0.97; structural form $\rho \le \frac{s_0}{k}\frac{h}{1-bh}$, $s_0$ 10, $b$ 2, $k$ hits per kill) ⟹ D rises iff $h > 0.34$, falls iff $h < 0.285$; 562 / 563 went through D 800–900 at hit 0.17–0.23 under the refill. sd of the 16-episode $\rho$ 0.030–0.039 (⟹ ≈ 0.045 on 8 episodes): the 0.3 threshold sits 4 sd below the regime, D only rises.
- D milestones: 300 at 148 k, 350 at 220 k, 400 at 257 k (steps 72 k then 37 k); 250–283 k: hit 0.353, $\rho$ 0.49, dry 0.67, ep 38 s.
- Probe s8 shot exports, side 300, hit/shell of shots fired < 2° off the best-aligned target by its distance: 0.81 (30–45 m, 119 shells), 0.64 (45–60, 198), 0.55 (60–80, 110), 0.48 (80–110, 96), 0.31 (110–150, 61), 0.35 (150–250, 126); < 5°: 0.75 / 0.55 / 0.44 / 0.34 / 0.30 / 0.30 ⟹ at s8 gunnery the 0.34 bar is out of reach of even aligned shots beyond ≈ 110 m (one save, small far bands).
- Scale: $d_{min}$ 26.5 / 37 / 42 m at D 250 / 350 / 400 with 32 tanks; game (side 500, 16 tanks) 75 m = side 707 at 32 tanks; match side 1000 150 m = side 1414. Default final side raised to 1414 on 2026-12-02 (`docs/decisions.md`), not in this run.
- Probe s0 at sides 707 / 1414 (game $d_{min}$ 75 / 150 m with 32 tanks): random floor 3 / 1286 and 2 / 1284 hits per shell (0.23 / 0.16 %), under one hit per episode, no kill ⟹ a fixed share of episodes on the game distribution from index 0 carries almost no hit signal (bar written beforehand: 1 %). See `probes/save_0.md`.
- Probe s9 side 350 (D 350, in distribution): hit/shell 0.359, trigger 0.778 aligned-and-close vs 0.268 off-axis, emptied 0.695, disarmed 0.389; aligned-shot ceiling beyond 80 m unchanged vs s8 (pooled < 2°: 0.385 → 0.400, < 5°: 0.313 → 0.284; per-band moves of ± 0.1–0.2 within noise). See `probes/save_9.md`.

