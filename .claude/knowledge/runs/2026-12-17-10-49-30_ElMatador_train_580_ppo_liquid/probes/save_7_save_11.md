# Run 580, save_7 vs save_11 — probe (gun held low)

| | |
|---|---|
| saves | save_7 (≈ 189 k), save_11 (≈ 297 k), frontier bin 1 |
| binary | `build/arenai_agent/arenai_agent_probe` built at `a4a15eba`, no inference diff with the run's code |
| sides, episodes, mode | 550 and 1000, 4 episodes, stochastic, GPU shared with training 580 |
| exports | `outputs/train_580_ppo_liquid/probes/save_{7,11}_side{550,1000}*` |
| question | the gun held at ≈ −20° when armed in the game match of save_11: elevation μ at its bound, or σ collapsed? |
| prediction | μ at bound ⟹ μsat ≫ 0 at s11, 0 at s7; σ collapse ⟹ σ canon_y ≪ at s11 than s7 |

## Summary (side 550 / side 1000)

| metric | s7 | s11 |
|---|---|---|
| armed canon relative elevation, median (°) | 2.1 / −0.1 | −2.4 / −13.0 |
| armed share below −5° | 0.21 / 0.32 | 0.40 / 0.66 |
| μ canon_y armed, median | 0.002 / 0.006 | 0.060 / 0.116 |
| σ canon_y armed, median | 0.246 / 0.265 | 0.165 / 0.289 |
| μsat (\|μ\| > 1.5) | 0 / 0 | 0 / 0 |
| ratio aligned < 5° only (trigger selectivity) | 1.97 / 1.08 | 3.42 / 3.24 |
| off-axis p_fire (≥ 20°) | 0.32 / 0.37 | 0.21 / 0.13 |
| hit / shell | 0.212 / 0.010 | 0.254 / 0.044 |
| first empty reserve, median (s) | 3.3 / 3.1 | 4.0 / 4.3 |
| tank-episodes emptied | 0.945 / 0.984 | 0.875 / 0.961 |
| turret < 5° | 0.503 / 0.279 | 0.550 / 0.287 |

## Reading

- The low gun is reproduced under train rules, mostly at side 1000 (median −13.0°, 66 % of armed
  time below −5°), less at side 550; s7 does not show it.
- Both predictions refuted: no μ saturation at either save (μsat 0), and σ canon_y at side 1000
  is not lower at s11 (0.289 vs 0.265); it is lower at side 550 only (0.165 vs 0.246).
- What changes is the mean canon_y command: median μ 0.006 → 0.116 at side 1000, 0.002 → 0.060 at
  side 550 — a small persistent bias, far from the bound, aligned with the drop. Its sign
  convention and the integration of canon_y into elevation are not checked here: a lead, not a
  cause.
- Trigger more selective at s11 (off-axis p_fire 0.37 → 0.13 at side 1000), yet the reserve is
  still emptied in about 4 s by 88–96 % of tanks: the dump stays.

## Next

- Whether μ canon_y > 0 lowers the gun, and whether the bias tracks the aim potential's
  target (arc toward the nearest enemy, terrain clearance), goes through `rl-hypothesis`.
