# Run 568, save_11 — turret σ under the rising α canon (side 500)

| field | value |
|---|---|
| save | save_11 (297 k), frontier bin 2 (445–594) open since 224.8 k |
| binary | `build/arenai_agent/arenai_agent_probe` at `e79a8768`, no inference diff vs `801b4d17` |
| setup | side 500, 4 episodes, 32 tanks, stochastic, economy 10 / 2 / 30, CUDA, GPU shared with training 568; 2026-12-05 21:46 |
| question | CSV α canon_x 3.3e-3 / α canon_y 1.2e-3 rising since 130–150 k: is the turret σ collapsing? |

| metric | 567 s3 | 568 s3 | 568 s5 | 568 s7 | 568 s11 |
|---|---|---|---|---|---|
| σ canon_x median (p10 / p90) | 0.285 (0.085 / 0.374) | 0.074 (0.057 / 0.121) | 0.066 (0.045 / 0.160) | 0.056 (0.042 / 0.140) | 0.068 (0.036 / 0.179) |
| σ canon_y median (p10) | 0.264 (0.084) | 0.104 (0.089) | 0.081 (0.062) | 0.068 (0.050) | 0.057 (0.035) |
| turret<5° | 0.50 | 0.64 | 0.64 | **0.69** | 0.57 ± 0.07 |
| trigger ratio aligned / off (p_fire off-axis) | 1.18 (0.53) | 1.03 (0.61) | 1.17 (0.61) | 1.15 (0.63) | **1.65 (0.47)** |
| p_zoom | 0.64 | 0.54 | 0.60 | 0.71 | 0.72 |
| hits per tank-second | 0.07 | 0.22 | 0.33 | 0.39 | **0.49 ± 0.04** |
| hit/shell | 0.11 | 0.21 | 0.26 | 0.29 | **0.32 ± 0.01** |

## Reading

- **No σ collapse**: median σ canon_x 0.056 → 0.068 (s7 → s11), canon_y 0.068 → 0.057, both ≫ the floor
  $e^{-5} = 0.0067$. Gaussian entropy per dim $\tfrac12\ln(2\pi e\sigma^2)$: −1.27 at σ 0.068 vs target −1 (σ 0.091).
  The turret sits ≈ 0.75× the target σ since s5: a **stalemate**, not a runaway — α keeps integrating the constant
  entropy deficit (log-α loss linear in the error) without moving σ, i.e. the $cF$ pull and the entropy bonus
  balance at σ ≈ 0.06–0.07. The CSV α growth measures this deficit, not a collapse.
- σ canon_x spread widens (p10 0.036, p90 0.179): σ becomes state-dependent.
- Trigger becomes selective between s7 and s11: ratio 1.15 → 1.65, off-axis p_fire 0.63 → 0.47.
- turret<5° drops 0.69 → 0.57 (≈ 1.7 sd), 100–200 m band 0.18 → 0.09, while hits per tank-second rise 0.39 → 0.49
  and hit/shell 0.29 → 0.32. Side 500 is now inside the trained range (bin 2, 445–594).
- Train rules only (M7).

## Markers

- α canon_x keeps growing as long as σ < 0.091; a sharp σ rise at a later save = entropy term winning (α large
  enough), watch turret<5° then.
- Trigger selectivity: next saves, ratio > 1.65 and off-axis det. firing.
