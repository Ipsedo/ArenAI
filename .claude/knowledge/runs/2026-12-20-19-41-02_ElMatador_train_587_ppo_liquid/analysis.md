# train_587_ppo_liquid — CSV reading at 65 k

## Header

| | |
|---|---|
| agent | ppo_liquid, 32 tanks |
| launch → last row | 2026-12-20 19:41 → 22:36, running |
| final index | 64.7 k (save_2 written 22:08; one save every ~73 min) |
| throughput | 22.2 k steps/h, 0.71 M tank-steps/h |
| effective commit | `a3156bc3` (certain): clean tree, binary built 19:41:01, `a41b33d0` is archive text only; `config.json` `critic_gae_lambda` 0.995 = default |

## What this run tests

584 + critic return targets at their own λ: $R_t = \hat A_t^{\gamma,\lambda_V} + V(s_t)$, $\lambda_V = 0.995$, advantage at $\lambda = 0.95$.
Single variable (`config.json` diff vs 584: `critic_gae_lambda` only; code diff: the λ split in
`ppo_objective` and the three trainers). Decision rule: `docs/decisions.md` row 2026-12-20,
probes side 290 at s4–s6, game match s6 vs 584 s6.

## CSV reading, equal index (16 k windows; 587 vs 584, 586 for scale)

| 48.8–65 k | 587 | 584 | 584 sd | better |
|---|---|---|---|---|
| hit | **0.245** | 0.223 | 0.016 | ↑ |
| kill/ep | **8.75** | 7.23 | 1.02 | ↑ |
| fire (shots/s) | 2.04 | 1.79 | 0.26 | none |
| dry | 0.523 | 0.562 | 0.060 | ↓ |
| s (lifetime, s) | 4.08 | 4.35 | 0.32 | ↑ |
| ep (s) | 10.1 | 10.6 | 0.35 | none |
| ev | 0.736 | **0.863** | 0.026 | ↑ |
| v | 0.173 | 0.039 | 0.006 | none (different targets) |
| Hc | −0.457 | −0.341 | 0.058 | none |

Bin 2 opens at 62.0 k (584: 63.8 k). Trigger kept (`fire` ≥ 1.4 throughout, rule threshold 0.1).

## Diagnosis

- Established (code-imposed): `v` 4× and `ev` lower than 584 — the λ_V 0.995 targets carry
  longer, noisier returns; not a fit failure.
- Within noise: `fire`, `dry`, `s`, `ep`, bin 2 date. `fire` sits above 584, the opposite
  direction of restraint, by 1 sd.
- Undecided, leaning to 587: `hit` +0.022 and `kill/ep` +1.5, ≈ 1.4 sd each, over one window.
- Not readable in the CSV: the opening salvo (`fire` blind to the dump), off-axis vs aligned
  p_fire, the critic's shell price — the three quantities of the decision rule.

## Options and markers

- Probe s2 (side 290) now: only checks « trigger lost iff aligned p_fire < 0.5 at s2 »; no
  restraint expected this early (584 and 586 showed none before s4).
- Probes s4 (≈ 108 k, ≈ 00:30), s5, s6 (≈ 162 k, ≈ 03:00), side 290: the decision rule.
- Mechanism check at s6: critic price of one shell through its memory ≥ 0.15 (586 s8: 0.08).
- CSV markers: `dry` diverging below 584 at bin 2 (584 0.56 at 49–65 k); `fire` falling while
  `hit` holds.
