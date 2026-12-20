# train_587_ppo_liquid — CSV reading at 112 k

## Header

| | |
|---|---|
| agent | ppo_liquid, 32 tanks |
| launch → last row | 2026-12-20 19:41 → 2026-12-21 00:43, running |
| final index | 112.4 k (save_4 written 00:31; one save every ~72 min) |
| throughput | 22.3 k steps/h, 0.71 M tank-steps/h |
| effective commit | `a3156bc3` (certain): clean tree, binary built 19:41:01, later commits are archive text and desktop preset only; `config.json` `critic_gae_lambda` 0.995 = default |

## What this run tests

584 + critic return targets at their own λ: $R_t = \hat A_t^{\gamma,\lambda_V} + V(s_t)$, $\lambda_V = 0.995$, advantage at $\lambda = 0.95$.
Single variable (`config.json` diff vs 584: `critic_gae_lambda` only; code diff: the λ split in
`ppo_objective` and the three trainers). Decision rule: `docs/decisions.md` row 2026-12-20,
probes side 290 at s4–s6, game match s6 vs 584 s6.

## CSV reading, equal index (24 k windows, mean ± sd)

| 88–112 k | 587 | 584 | better |
|---|---|---|---|
| hit | **0.242 ± 0.008** | 0.231 ± 0.017 | ↑ |
| kill/ep | **9.56 ± 0.48** | 8.24 ± 0.94 | ↑ |
| fire (shots/s) | 2.10 ± 0.28 | 2.00 ± 0.29 | none |
| dry | 0.519 ± 0.063 | 0.530 ± 0.063 | ↓ |
| s (lifetime, s) | 3.92 ± 0.28 | 3.99 ± 0.28 | ↑ |
| miss (m) | 33.2 ± 0.7 | **28.2 ± 1.9** | ↓ |
| ev | 0.749 ± 0.031 | **0.862 ± 0.037** | ↑ |
| Hc | −0.79 ± 0.06 | −0.62 ± 0.07 | none |

At 64–88 k: hit 0.229 vs 0.197 (584 sd 0.025), kill/ep 8.47 vs 6.50 (584 sd 1.34).
Frontier state 2 (bin 2 open): 587 hit / kill 0.236 / 9.03, 584 0.219 / 7.65 (584's state 2
lasts to 125 k). Bin 3 not open at 112 k (584: 126 k).

Breaks:
- ~64 k: bin 2 opens; `miss` 24.7 → 31.0 → 33.6 m, `hit` 0.247 → 0.228 then back to 0.249 by
  111 k; `skip` leaves 0 and reaches 0.025; `kl` 0.018 → 0.027.
- ~90 k: `alpha_canon_x/y` turn up (4.4e-4 → 6.0e-4) while the four other α keep decaying: the
  turret dims sit at or under their entropy target. `Hc` −0.86, target −1: no σ collapse.
- `ev` dips to −0.3 (46 k) and ≈ 0 (≈ 85 k) on single rows, recovers the next row.

## Diagnosis

- Established (code-imposed): `v` higher and `ev` lower than 584 — the λ_V 0.995 targets carry
  longer, noisier returns.
- Leaning to 587, not established: `kill/ep` +1.3 to +2.0 over two consecutive windows (1.4–1.5
  sd of 584), `hit` +0.01 to +0.03 (≤ 1.3 sd). Same direction since 30 k.
- Within noise: `fire`, `dry`, `s`, `ep`. No restraint readable in the CSV: `dry` 0.52 vs 0.53,
  `fire` above 584.
- `miss` +5 m above 584 at equal index while `hit` is higher: undecided (spawn sides differ:
  587 side 418 at 81–96 k).
- Not readable in the CSV: opening salvo, off-axis vs aligned p_fire, critic shell price.

## Options and markers

- Probe s4 (side 290, written 00:31): first point of the decision rule.
- Probes s5 (≈ 01:43), s6 (≈ 02:55), then game match s6 vs 584 s6.
- Mechanism check at s6: critic price of one shell through its memory ≥ 0.15 (586 s8: 0.08).
- CSV markers: bin 3 date vs 584's 126 k; `alpha_canon` climb continuing; `skip` beyond 0.04
  (584 state 3: 0.039).
