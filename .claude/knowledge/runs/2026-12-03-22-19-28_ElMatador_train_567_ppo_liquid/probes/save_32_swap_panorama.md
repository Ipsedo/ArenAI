# Run 567, save_32 — panoramas swapped between tanks (side 500)

| field | value |
|---|---|
| save | save_32, 864 k, frontier bin 3 (595–794) open |
| binary | `build/arenai_agent/arenai_agent_probe` at `579eab76`; no inference diff vs run code `1d6d7c31` |
| setup | side 500, 4 episodes, 32 tanks, stochastic, run economy (10 / 2 / 30), `--swap_panorama` on the second probe; GPU shared with training 567; 2026-12-05 01:06–01:10 |
| question | does 567 s32 read its panorama? Asked before testing a chassis-fixed panorama frame (developer's idea, 2026-12-05) |
| rule (written before) | turret command and time on target unchanged ⟹ panorama not read; they degrade ⟹ read |

Metrics on step ≥ 10; per-episode mean ± sd (4 episodes) where given. Script: session scratchpad `swap_cmp.py` (not kept).

| | s32 as is | panoramas swapped |
|---|---|---|
| μ canon_x in the tank-episode's majority sign | 0.63 | 0.65 |
| median \|μ canon_x\| | 0.23 | 0.22 |
| best target within 5° (turret<5°) | 0.58 ± 0.08 | 0.52 ± 0.09 |
| nearest < 60 m: gun within 5° / > 90° off | 0.29 / 0.28 | 0.29 / 0.32 |
| nearest 60–100 m: gun within 5° | 0.26 | 0.26 |
| nearest 100–200 m: gun within 5° | 0.15 ± 0.04 | 0.13 ± 0.02 |
| trigger p_al / p_off | 0.51 / 0.08 | 0.77 / 0.06 |
| hits per tank-second | 0.27 ± 0.05 | 0.19 ± 0.07 |
| hit/shell | 0.36 ± 0.04 | 0.34 ± 0.04 |
| episode length (s) | 35 ± 9 | 49 ± 25 |
| critic value mean / sd | −0.01 / 0.29 | −0.04 / 0.24 |

- **Turret command and time on target unchanged within sds ⟹ the actor's turret does not use the panorama bearings at s32**,
  as 562 s15. Same verdict under the 567 curriculum and game shell rule.
- Hits per tank-second −30 %, larger than 562 (−9 / −19 %), but within the episode spread (swapped ep 3 0.26 > as-is ep 4
  0.23) and confounded by longer episodes (fewer kills ⟹ survivors differ). Undecided, small at most.
- The swap reaches the networks: critic value sd 0.29 → 0.24 at unchanged turret behaviour.
- 567 s32 hardly sweeps (one sign 0.63 vs 0.90 for 562 s15): the loss of the sweep is not panorama-driven.
- p_al rests on n = 82 aligned & < 40 m decisions (noise).
