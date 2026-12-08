# Run 570, save_36 — panorama decoding and swap (side 500)

| field | value |
|---|---|
| save | save_36 (≈ 985 k, bins 0–3 open); reference save_4 (≈ 108 k, [probe](save_4_panorama.md)) |
| binary | `build/arenai_agent/arenai_agent_probe` at `3f813b7e`, inference diff vs `37d5f521` = clang-format only |
| setup | side 500, 8 episodes, 32 tanks, stochastic, economy 10 / 2 / 30, CUDA, GPU shared with training 570; `--features --panorama_features` pass, then `--swap_panorama` pass; 2026-12-07 23:31–23:41, decoding 23:46–23:49 |
| question | the developer's game label on s36: « en jeu j'ai remarqué qu'il l'utilise mais que de près » |
| rule (written before) | near only ⟹ side decoding high < 60 m and ≈ 0.5 at 100–200 m (as s4); otherwise side decoding > 0.6 at 100–200 m |

## Decoding (`panorama_bearing_decoding.py`, linear, CV by tank-episode, AUC; nearest living enemy)

| task, band | panorama enc. s4 | panorama enc. s36 | head inputs s36 | main-view enc. s36 | shuffled s36 |
|---|---|---|---|---|---|
| side, < 60 m | **0.844** | 0.761 | 0.696 | 0.520 | 0.487 |
| side, 60–100 m | **0.689** | 0.668 | 0.646 | 0.482 | 0.495 |
| side, 100–200 m | 0.530 | 0.550 | 0.542 | 0.509 | 0.494 |
| rear, < 60 m | **0.849** | 0.779 | 0.813 | 0.773 | 0.487 |
| rear, 60–100 m | – | 0.623 | 0.660 | 0.563 | 0.495 |

200–400 m band: n 811 / 974, unreliable (one-class folds warn).

## Swap (step ≥ 10; ± = sd over 8 episodes)

| metric | s4 as is | s4 swap | s36 as is | s36 swap |
|---|---|---|---|---|
| turret<5° | 0.512 ± 0.054 | 0.428 ± 0.048 | **0.618 ± 0.052** | 0.467 ± 0.081 |
| hit/shell | 0.191 | 0.156 | **0.386** | 0.350 |
| hits per tank-second | 0.153 ± 0.064 | 0.103 ± 0.057 | **0.263 ± 0.151** | 0.149 ± 0.048 |
| turret<5°, best target < 60 m | 0.710 | 0.577 | 0.621 | 0.560 |
| turret<5°, 60–100 m | 0.614 | 0.503 | 0.826 | 0.720 |
| turret<5°, 100–200 m | 0.332 | 0.302 | 0.610 | 0.494 |
| turret<5°, > 200 m | 0.477 | 0.430 | 0.500 | 0.304 |
| one-sign μ canon_x | 0.514 | 0.518 | 0.502 | 0.523 |

## Reading
- **Superseded 2026-12-08** ([save_36_far.md](save_36_far.md)): the 100–200 m AUC 0.550 comes from an under-fitted decoder; a better-fitted one gives 0.656 — reach graded, not near-only.
- Verdict: **near-only confirmed** — the panorama encodes the side of the nearest enemy < 100 m (0.761 / 0.668) and not beyond (0.550 at 100–200 m, as s4 0.530). Agrees with the developer's label.
- Read by the turret more than at s4: swap Δ turret<5° −0.151 (≈ 3.5 se of the 8-episode means; s4 −0.084), hits/tank-s −43 % (s4 −33 %).
- The swap also lowers far alignment (> 200 m 0.50 → 0.30) although far bearing is not encoded: an indirect effect — a swapped panorama shows phantom near enemies and pulls the turret off the far target. Lead, not established (no direct test).
- Near-range decoding slightly below s4 (0.761 vs 0.844), mid-range equal: the panorama's reach did not grow over 108 → 985 k.
- Aim at s36 far better than s4 at 60–200 m (turret<5° 0.83 / 0.61 vs 0.61 / 0.33) — from the main view, not the panorama. No sweep (0.50).
