# 562 save_0 and save_15 — probe (2026-12-01)

Run 562. save_15 ≈ 405 k, D 900 (run running, GPU shared with it); save_0 = untrained reference. Binary
`build/arenai_agent/arenai_agent_probe` built 00:41 = run code `48b3ac5f` (no source newer than the binary, no code diff
since; script labels it `3e7ca018` by mtime ⟹ `--force`, as for s12). Train rules, 32 tanks, 4 episodes × sides
550 / 1000, stochastic. Launch authorised by the developer (G7); 9 min 46 s (s0) + 8 min 27 s (s15).

Question asked beforehand: are the constant turret rotation and the mean aim potential ≈ 0.20 of s12 learned, or present
from initialisation? Readings: `.claude/skills/rl-hypothesis/scripts/aim_potential_readings.py <probe prefix>`
(bands on the nearest living enemy).

## Standard metrics, save_15 (reference 557 s14, D 850 — indicator, not at equal D)

| side | measure | 562 s15 | 562 s12 | 557 s14 |
|---|---|---|---|---|
| 550 | p_al / p_off | 0.796 / 0.054 | **0.888** / 0.057 | 0.824 / **0.052** |
| 550 | hit/shell | 0.265 | 0.191 | **0.278** |
| 550 | turret < 5° | 0.132 | 0.083 | **0.138** |
| 550 | σ canon x / y | 0.357 / 0.176 | 0.378 / 0.255 | 0.185 / 0.078 |
| 550 | % emptied, empty_s | **0.492**, 8.0 s | 0.711, 9.1 s | 0.516, 11.4 s |
| 1000 | p_al / p_off | 0.769 / 0.044 | **0.849** / 0.054 | 0.841 / **0.033** |
| 1000 | hit/shell | **0.217** | 0.115 | 0.172 |
| 1000 | turret < 5° | **0.107** | 0.080 | 0.104 |
| 1000 | % emptied, empty_s | **0.656**, 12.7 s | 0.812, 13.3 s | 0.703, 19.3 s |

n aligned & close 455 / 294 (side 1000 under the ~300 floor). Deterministic aligned p > 0.5: 0.42 / 0.30.

## Aim potential and turret command across saves (sides 550 / 1000)

| measure | s0 (untrained) | s12 | s15 |
|---|---|---|---|
| mean `aim_p` (scale 0.30) | 0.205 / 0.199 | 0.196 / 0.200 | 0.202 / 0.201 |
| share of decisions with μ canon_x > 0 | 0.56 / 0.57 | 0.09 / 0.08 | 0.11 / 0.09 |
| median \|μ canon_x\| (pre-tanh) | 0.00 | 0.92 / 0.91 | 0.82 / 0.80 |
| nearest < 60 m: gun within 5° of it | 0.03 / 0.02 | 0.17 / 0.16 | 0.19 / 0.22 |
| nearest < 60 m: gun > 90° off it | 0.49 / 0.48 | 0.37 / 0.37 | 0.38 / 0.36 |
| nearest 60-100 m: gun within 5° | 0.02 / 0.02 | 0.05 / 0.07 | 0.08 / 0.11 |
| nearest 100-200 m: gun within 5° | 0.03 / 0.03 | 0.03 / 0.03 | 0.04 / 0.03 |
| P, nearest < 60 m, gun within 5° / > 90° off | 0.25 / 0.20 | 0.27 / 0.20-0.21 | 0.28 / 0.21 |
| μ turns toward the nearest, < 60 m, 5-30° / 30-90° / 90-180° off | 0.52-0.53 / 0.49-0.50 / 0.49-0.51 | 0.66 / 0.58-0.59 / 0.53 | 0.64-0.67 / 0.55-0.57 / 0.53 |
| same, nearest 100-200 m | 0.47-0.52 / 0.48-0.53 / 0.43-0.52 | 0.50 / 0.50 / 0.49-0.51 | 0.50 / 0.50 / 0.50 |
| credit of a > 5° closing step, < 60 m, 5-30° / 90-180° off | +0.006-0.007 / −0.0001 | +0.017 / +0.0008 | +0.016 / −0.0003 to −0.0001 |
| corr(γP′−P, γV′−V), all bands | −0.04 to +0.04 | −0.03 to +0.14 | −0.03 to +0.15 |

## Reading

- **The mean potential is the untrained one**: 0.20 at s0, s12 and s15 on both sides. 405 k index of shaping have not
  raised it; it cannot, the maximum over every enemy in sight grants 0.20 with the gun 90-180° off a < 60 m enemy and
  0.25-0.28 on it, at every save.
- **The constant rotation is learned**: absent at s0 (μ ≈ 0, both signs), one direction on 89-92 % of decisions at s12
  and s15, median |μ| 0.91 → 0.81 (tanh 0.72 → 0.67, ≈ 13 → 12° per decision).
- **Aim exists under 60 m only**: gun within 5° of the nearest enemy 3 % (s0, = uniform 2.8 %) → 16-17 % → 19-22 %;
  60-100 m 2 % → 5-7 % → 8-11 %; 100-200 m 3 % at every save. It is a brake on a target entering ±30° of the sweep
  (|μ| 0.07 within 5°, 0.31-0.45 at 5-30°), not a turn toward a target: beyond 30° off, or beyond 100 m, μ goes toward
  the nearest enemy at 0.50-0.59, and the gun stays > 90° off a < 60 m enemy on 36-38 % of decisions (untrained 0.48-0.49).
- The potential's credit for turning toward a < 60 m enemy on the flank or behind (90-180° off) is nil at every save
  (−0.0003 to +0.0008 per closing step, vs +0.016-0.017 once within 30°).
- The critic does not carry the potential at s15 either (correlation of γP′−P with γV′−V ≤ 0.15, expected strongly negative).
- Train-rule indicators s15 vs s12: hit/shell 0.27 / 0.22 vs 0.19 / 0.12, reserve emptied 0.49 / 0.66 vs 0.71 / 0.81, canon σ_y
  0.18-0.19 vs 0.26; at the level of 557 s14 (D 850). Indicator, game effect not measured.

## Conclusions

- Established (train rules, one seed, three saves): rotation learned and one-directional; aim = brake under 60 m only;
  mean potential unchanged from initialisation; potential credit nil for a near enemy outside ±30°.
- Not established: that the saturation of the potential causes the sweep — run 561 (distance-weighted potential) swept in
  game too, and runs 550 / 551 without any potential.
