# Run 568, save_3 — panoramas swapped between tanks (side 500), vs 567 save_3

| field | value |
|---|---|
| saves | 568 save_3 and 567 save_3, both 81 k, frontier bin 0 (side 250–334) |
| binary | `build/arenai_agent/arenai_agent_probe` at `e79a8768` (built 12:23); diff vs run code only in other probe tools (`on_transition` signature) and probe exports — no inference diff; launched directly (wrapper has no `--swap_panorama`) |
| setup | side 500 (> trained sides), 4 episodes, 32 tanks, stochastic, run economy 10 / 2 / 30, CUDA, GPU shared with training 568; 2026-12-05 16:00–16:03 |
| rule (written before) | turret command and time on target change beyond the episode spread when swapped ⟹ panorama read; unchanged ⟹ not read (567 s32, 562 s15: not read) |

Metrics on step ≥ 10; ± = sd over 4 episodes. Script: session scratchpad `swap_cmp.py` (not kept; reproduces the 567 s32 table within 0.01).

| metric | 568 as is | 568 swap | 567 as is | 567 swap |
|---|---|---|---|---|
| μ canon_x in the tank-episode's majority sign | 0.58 | 0.59 | 0.61 | 0.59 |
| median \|μ canon_x\| | 0.15 | 0.16 | 0.19 | 0.19 |
| median σ canon_x | **0.074** | 0.077 | 0.285 | 0.277 |
| turret<5° (best target) | **0.63 ± 0.03** | 0.59 ± 0.04 | 0.49 ± 0.03 | 0.43 ± 0.05 |
| nearest < 60 m: gun < 5° / > 90° off | 0.21 / 0.46 | 0.36 / 0.37 | 0.26 / 0.34 | 0.25 / 0.34 |
| nearest 60–100 m: gun < 5° | **0.20** | 0.18 | 0.14 | 0.12 |
| nearest 100–200 m: gun < 5° (n ≈ 1.5–2.4 k) | **0.21** | 0.07 | 0.07 | 0.06 |
| hits per tank-second | **0.221 ± 0.041** | 0.191 ± 0.097 | 0.071 ± 0.030 | 0.089 ± 0.032 |
| hit/shell (log) | **0.21 ± 0.02** | 0.18 ± 0.05 | 0.11 ± 0.04 | 0.13 ± 0.03 |
| critic value mean / sd | 0.09 / 0.24 | 0.08 / 0.22 | −0.07 / 0.22 | −0.08 / 0.24 |

## Reading

- **Swap verdict: panorama not read by the turret at s3, in either run.** turret<5° drops 0.04 (568) and 0.06 (567),
  ≈ 1 episode sd each, same size in both; one-sign share and |μ| unchanged. Plan rule ⟹ not read (early save;
  the plan's decision point is the save at 567 s25's index).
- 568 band shifts under swap go both ways (< 60 m better, 100–200 m worse on n ≈ 1.5 k): no consistent sign,
  not counted.
- Not a swap effect but established beyond sds at equal index: 568 aims more and hits more than 567 at side 500
  — turret<5° 0.63 vs 0.49, hits/tank-s ×3.1, hit/shell 0.21 vs 0.11 — and its turret-yaw σ is ×3.9 narrower
  (0.074 vs 0.285), consistent with `alpha_canon_x` rising from 67 k in the CSV. One seed each.
- Train rules only (M7): nothing here says « better in game ».

## Next

- Same swap at the next saves is cheap (≈ 45 s per pass). Plan read point unchanged: save ≈ 25 + bearing
  decoding (`panorama_bearing_decoding.py`) + game match.
- Marker: turret-yaw σ 0.074 at 81 k — watch for collapse (σ → floor) with `alpha_canon_x` at the next probe.
