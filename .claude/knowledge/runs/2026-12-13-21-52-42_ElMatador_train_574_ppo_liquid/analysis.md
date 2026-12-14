# train_574_ppo_liquid — CSV reading at 34 k

## Header

- Agent ppo_liquid, launched 2026-12-13 21:52 (config.json mtime), last row 23:10, **running**, index 34 162 (≈ save_1), 26.4 k steps/h, 0.84 M tank-steps/h (32 tanks).
- Effective commit `c0b7920c` (high confidence: clean tree at launch, no commit since, config = defaults at `c0b7920c`, `aim_shaping_scale` 3).

## What this run tests

Plan `.claude/plans/2026-12-13_shell-pass-reward.md`, E4. Versus reference 571 (`b38d906d`; 573's heading jump removed in `6e168cc1`):

1. part 1 — landed-shell reward $R(d) = e^{-d^2/2\cdot 2^2} - 0.1\,(1 - e^{-d^2/2\cdot 15^2})$ replaces $3\,d_{dealt}$;
2. part 2 — aim potential $\Phi$ = bell of the would-be passing distance ($\sigma_p$ 2 m) over enemies in sight, replacing the knee profile on the nearest enemy;
3. `aim_shaping_scale` 1 → 3.

Launched with defaults ⟹ parts 1 + 2 together: **confounded** (plan P8); the outcome cannot be attributed to one part. `r_hit` (now $\sum R$) and `aim_p` (now the bell) change meaning: never compared with earlier runs.

Protocol: early stop at 100–150 k iff `fire` < 0.05 with `hit` not rising; decision at save_32 by game match vs 571 save_32 (rule E4).

## CSV reading (frontier bin 0 throughout, all three runs; equal index ⟹ equal frontier state)

| index | run | hit ↑ | kill/ep ↑ | fire | dry ↓ | miss (m) ↓ | Hc | clip | kl |
|---|---|---|---|---|---|---|---|---|---|
| 0–12 k | 571 | 0.068 | 0.99 | 0.52 | 0.851 | 24.1 | 0.100 | 0.066 | 0.0042 |
| | 573 | 0.072 | 0.34 | 0.57 | 0.840 | 24.4 | 0.103 | 0.084 | 0.0050 |
| | 574 | **0.081** | **1.32** | 0.63 | **0.814** | **23.9** | 0.094 | 0.098 | 0.0055 |
| 12–24 k | 571 | 0.077 | 1.21 | 0.58 | 0.843 | 24.2 | 0.081 | 0.092 | 0.0060 |
| | 573 | 0.132 | 1.46 | 0.67 | 0.819 | 22.8 | 0.059 | 0.131 | 0.0084 |
| | 574 | **0.160** | **4.86** | 0.80 | **0.768** | **22.7** | 0.011 | 0.208 | 0.0151 |
| 24–35 k | 571 | 0.081 | 1.53 | 0.63 | 0.828 | 23.5 | 0.059 | 0.112 | 0.0071 |
| | 573 | 0.152 | 2.73 | 0.62 | 0.836 | **20.9** | 0.044 | 0.150 | 0.0099 |
| | 574 | **0.207** | **7.59** | 0.78 | **0.781** | 21.8 | −0.063 | 0.235 | 0.0205 |

- Break ≈ 10 k: `hit` and `kill` leave their floor together, `fire` up 0.6 → 0.8; 574 at 30 k ≈ 571 at 60–100 k (hit 0.176, kill 5.1) and 573 at 60–100 k (0.233 / 7.2).
- Optimisation runs hotter from the start: `kl` and `clip` ×2 vs 571 at equal index, `Hc` monotone 0.12 → −0.09 (571 still +0.06 at 30 k), first skipped minibatches at 33 k (0.0017). α all at floor, decaying.
- `dry` 0.78 vs 0.83 (571) at 24–35 k: 1.5–2 sd of the 15 k window, within the reserve noise floor (×2) — undecided.
- `ev` single dip −0.14 at 13 k, isolated.
- `aim_p` (new bell) 0.03 → 0.17–0.20: the gun spends more time on a line passing within a few metres of an enemy in sight.

## Diagnosis

- Established (train rule, one seed): faster early learning of hit and kill than 571 and 573 at equal index and frontier state; trigger far from extinction (fire 0.78 ≫ 0.05 — the early stop rule is not met).
- Within noise: reserve (`dry`).
- Undecided: whether the gain is aim (gun settling, fine error) or trigger; which part carries it (confounded); whether the faster σ narrowing (Hc) leads to an earlier KL regime like 571's at 345 k.

## Options and markers (no decision)

- Marker at 100–150 k: fire, hit, Hc, skip; bin 1 opening (571 261 k, 573 163 k).
- Indicator at save_19: true-geometry probe (both errors within 1° at 60–100 / 100–150 m vs 571 save_19) — launch under G7.
- Decision at save_32: game match vs 571 save_32, rule E4.

## Update at 289 k (2026-12-14 06:47, ≈ save_10, running, 32.4 k steps/h)

Bin 1 at 78 k (571 261 k, 573 163 k); bin 2 closed. Equal-index windows (mean ± sd over rows):

| index | run | hit ↑ | kill/ep ↑ | miss (m) ↓ | dry ↓ | ep (s) | Hc | kl | skip ↓ |
|---|---|---|---|---|---|---|---|---|---|
| 120–180 k | 571 | 0.252 ± 0.019 | 9.4 | **21.6** | 0.756 | 23.5 | +0.004 | 0.018 | **0.002** |
| | 573 | **0.310** ± 0.014 | 13.2 | 19.7 | **0.710** | 28.2 | −0.17 | 0.019 | 0.003 |
| | 574 | 0.286 ± 0.012 | **14.1** | 28.1 | 0.729 | 25.1 | −0.58 | 0.037 | 0.119 |
| 230–290 k | 571 | 0.333 ± 0.009 | 16.2 | **22.2** | 0.696 | 29.9 | −0.25 | 0.028 | 0.022 |
| | 573 | **0.362** ± 0.012 | **17.1** | 23.8 | **0.621** | 51 | −0.07 | 0.016 | **0.009** |
| | 574 | 0.326 ± 0.012 | 16.8 | 29.2 | 0.700 | 35.2 | −0.73 | 0.042 | 0.254 |

(573's row miss 19.7 at 120–180 k is the best of that slice; table bolding per slice.)

- The 34 k lead is gone: hit / kill/ep at 230–290 k ≡ 571 within sd, below 573 (−0.036 hit, 3 sd). Plateau hit 0.31–0.35 since ≈ 250 k.
- Miss distance of landed shells **larger**: 28–29 m from ≈ 115 k vs 22–24 m (571 / 573), rising 23 → 29 m from 86 k while hit rose — the reward pays passes near a centre, yet the mean landed miss grows (lead, not cause: the mean mixes the shells that hit and those landing far; a probe reads the per-shot distribution).
- KL regime from ≈ 100 k: skip 0.025 (86 k) → 0.30 (289 k), kl 0.04 near target 0.05, Hc −0.73; 571 reached skip 0.24 only at ≈ 345 k. `alpha_canon_x` off floor and rising from 112 k (3.4e-4 → 1.25e-3): yaw σ under its target (571: 1245 k).
- `fire` / `dry` single-row extremes (fire 0.009 at 279 k, ev −1.78 at 289 k) are isolated rows of short windows.
- Undecided: whether the earlier bin-1 opening carries the equal-index comparison (574 spends more of its rows at sides 300–420); at equal frontier state bin 1, 574 hit 0.293 vs 0.365 / 0.361 mixes training time.

Markers: save_19 true-geometry probe (plan indicator); KL regime (skip > 0.3) and miss trend; decision at save_32 game match vs 571 save_32.
