# Run 568, save_4 / save_5 — panoramas swapped between tanks (side 500)

| field | value |
|---|---|
| saves | save_4 (108 k), save_5 (135 k), frontier bin 0 |
| binary | `build/arenai_agent/arenai_agent_probe` at `e79a8768`, no inference diff vs `801b4d17` (as [save_3](save_3.md)) |
| setup | side 500, 4 episodes, 32 tanks, stochastic, economy 10 / 2 / 30, CUDA, GPU shared with training 568; 2026-12-05 17:25–17:28; requested by the developer |
| rule | as save_3: turret command / turret<5° change beyond the episode spread when swapped ⟹ panorama read |

± = sd over 4 episodes; step ≥ 10.

| metric | s3 as is | s3 swap | s4 as is | s4 swap | s5 as is | s5 swap |
|---|---|---|---|---|---|---|
| one sign μ canon_x | 0.58 | 0.59 | 0.59 | 0.58 | 0.58 | 0.58 |
| median \|μ canon_x\| | 0.15 | 0.16 | 0.16 | 0.16 | 0.14 | 0.14 |
| median σ canon_x | 0.074 | 0.077 | 0.096 | 0.107 | 0.066 | 0.068 |
| turret<5° | 0.63 ± 0.03 | 0.59 ± 0.04 | 0.61 ± 0.04 | 0.52 ± 0.05 | 0.64 ± 0.04 | 0.59 ± 0.07 |
| nearest 100–200 m: gun < 5° (per episode) | 0.11 ± 0.19 | 0.04 ± 0.04 | 0.10 ± 0.11 | 0.05 ± 0.04 | 0.15 ± 0.08 | 0.10 ± 0.09 |
| hits per tank-second | 0.22 ± 0.04 | 0.19 ± 0.10 | 0.35 ± 0.15 | 0.23 ± 0.08 | 0.33 ± 0.02 | 0.25 ± 0.14 |
| hit/shell | 0.21 ± 0.02 | 0.18 ± 0.05 | 0.22 ± 0.05 | 0.23 ± 0.03 | 0.26 ± 0.01 | 0.21 ± 0.05 |

## Reading

- **Panorama still not read at s4 and s5.** Swap Δ turret<5°: −0.04 / −0.09 / −0.05 at s3 / s4 / s5; s4 ≈ 1.4 combined
  sd, s3 and s5 < 1 sd; turret command (one sign, |μ|) identical. 567 references: −0.06 (s3), −0.05 (s32).
- Sign is negative at every save in both runs: a small common swap effect (≈ −0.05) may exist, but it is the same
  size in 567, whose turret is established as not reading the panorama ⟹ not attributable to the shaping change.
- 100–200 m band lower when swapped at all three saves, but per-episode values range 0.00–0.45 (one episode
  carries s3): noise.
- Hits per tank-second 0.22 → 0.35 / 0.33 from s3 to s4 / s5; hit/shell 0.21 → 0.26 at s5. Turret-yaw σ 0.066–0.096,
  no collapse trend over s3–s5.
