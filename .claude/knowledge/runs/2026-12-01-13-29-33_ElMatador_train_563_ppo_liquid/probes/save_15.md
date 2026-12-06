# 563 save_15 — probe (2026-12-01)

Run 563, save_15 ≈ 405 k, D 900 (run running, GPU shared). Binary `build/arenai_agent/arenai_agent_probe` built 13:11
= run code (`--check-only`: no inference diff). Train rules, 32 tanks, 4 episodes × sides 550 / 1000, stochastic.
Launch authorised by the developer (G7), 22:34 → 22:43. Question: does the policy still sweep the turret (562 label)?
Reference: 562 s15 (same index, same D; `../../…_train_562_ppo_liquid/probes/save_15.md`).

| measure (550 / 1000) | 563 s15 | 562 s15 |
|---|---|---|
| share of decisions with μ canon_x > 0 | 0.86 / 0.91 | 0.11 / 0.09 |
| median \|μ canon_x\| (pre-tanh) | 0.70 / 0.77 | **0.82 / 0.80** |
| nearest < 60 m: gun within 5° | **0.24 / 0.29** | 0.19 / 0.22 |
| nearest 60-100 m: gun within 5° | **0.14 / 0.19** | 0.08 / 0.11 |
| \|μ\| gun within 5° of nearest, < 60 / 60-100 / 100-200 m (side 1000) | 0.06 / 0.06 / 0.41 | — |
| \|μ\| gun > 5° off, any band (side 1000) | 0.35–0.80 | — |
| turret < 5° | **0.186 / 0.154** | 0.132 / 0.107 |
| hit / shell | 0.215 / 0.131 | **0.265 / 0.217** |
| % emptied, empty_s | 0.641, 5.7 s / 0.750, 6.9 s | **0.492, 8.0 s / 0.656, 12.7 s** |
| p_al / p_off | **0.925** / 0.118, **0.882** / 0.092 | 0.796 / **0.054**, 0.769 / **0.044** |

Reading:
- Sweep: still there. The turret command keeps one sign on 86–91 % of decisions (direction reversed vs 562, same
  one-directionality), median |μ| 0.70–0.77 — barely below 562.
- New: the sweep brakes on the nearest enemy up to 100 m (|μ| 0.06 within 5°, vs 0.33–0.80 off-target), partially at
  100–200 m (0.41 side 1000); 562 braked under 60 m only. Hence gun-within-5° ×1.3–1.7 at < 100 m.
- Toward-turning (`mu_toward`) only 0.55–0.73 at 5–30° under 60 m, ≈ 0.50 beyond 100 m: away from the nearest it
  rotates in its fixed direction, not toward the target.
- Trigger: more willing when aligned (p_al 0.88–0.93) but also off-axis (p_off 0.09–0.12, ×2 vs 562) ⟹ reserve
  empties sooner (5.7–6.9 s vs 8.0–12.7 s), hit / shell lower.

Established (train rules, one seed): sweep + brake, brake range extended to ≈ 100 m by piece 8 / 9 (confounded).
