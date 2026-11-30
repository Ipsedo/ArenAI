# 558 save_14 vs save_21 — trigger probe (2026-11-28)

s14 ≈ 380 k D 850, s21 ≈ 567 k D 900 (stall). Binary `build/arenai_agent/arenai_agent_probe` 21:43, dated by the
script to `5ea2a8c8` but holding the uncommitted `5f3a41fe` code (loads the 4-block net, exports the aim mask, which
exist only there) ⟹ `--force`. Sides 550 / 1000, 4 episodes, stochastic, training on the same GPU.

Decision rule written before: p_al ↓ toward p_off or < 0.5 everywhere ⟹ trigger collapse; p_al held and ratio ↑ ⟹
selective restraint (look at reward/economy); turret<5° ↓ ⟹ aim regression.

| side 550 / 1000 | s14 | s21 |
|---|---|---|
| p_fire aligned < 5° & < 40 m | **0.63** / **0.56** | 0.19 / 0.18 |
| p_fire aligned < 5° (any distance) | **0.38** / **0.155** | 0.12 / 0.046 |
| p_fire off-axis ≥ 20° | 0.017 / 0.010 | 0.003 / 0.002 |
| gap p_al − p_off | **0.61** / **0.55** | 0.18 / 0.18 |
| ratio | 36 / 55 | 57 / 95 |
| deterministic p > 0.5, aligned | **0.42** / **0.17** | 0.08 / 0.025 |
| shots / tank / s | 0.81 / 0.36 | 0.43 / 0.18 |
| hit / shell | **0.27** / **0.24** | 0.26 / 0.21 |
| turret < 5° | 0.23 / 0.17 | **0.29** / **0.25** |
| median turret angle (°) | 14.5 / 12.9 | **9.1** / **9.8** |
| 1st empty reserve median (s) | 7.4 / 10.8 | 16.2 / 24.8 |
| p_zoom | 0.73 / 0.67 | 0.85 / 0.84 |

Verdict: **trigger collapse**. p_fire falls ×3 everywhere, aligned included (gap 0.6 → 0.18); the ratio rises only
because the off-axis level falls further. In deterministic mode (the game) an aligned close target triggers 2.5-8 %
of the time vs 17-42 % at s14. Not selective restraint; aim did not regress (turret < 5° up, median angle 13-15° →
9-10°). Cause of the collapse not established (α_fire on its 1e-4 floor from 250 k; CSV `Hd` 0.33 → 0.07 mixes zoom,
p_zoom 0.67-0.73 → 0.84-0.85).
