# 571 save_32 (884 k) — true-geometry probe, sides 500 / 1000

Launch authorised (G7, 2026-12-09, « Match + sonde »), 21:12–21:18, GPU shared. Throw-away build B
at `b38d906d` (see `save_19_truegeom.md`), scratchpad run folder (config.json missing, see
`matches/save_32.md`). 8 episodes per side, sampled actions. Reference: 570 save_36
`save_36_side500_truegeom_ep8_feat` (no 570 side-1000 true-geometry probe exists).

| nearest within 5°, side 500 | 571 s32 60–100 / 100–150 m | 570 s36 60–100 / 100–150 m |
|---|---|---|
| gun yaw motion per decision | **0.30° / 0.38°** | 2.45° / 2.93° |
| median \|yaw\| / \|pitch\| | **1.02° / 0.76°**, **1.31° / 0.76°** | 1.76° / 1.29°, 1.98° / 1.54° |
| both errors within 1° | **0.321 / 0.316** | 0.127 / 0.085 |
| hit, shots on nearest, all | 0.49 / 0.27 | **0.52 / 0.33** |
| hit, shots on nearest, clear path | **0.63** / 0.31 | 0.57 / **0.37** |
| hit, both < 1° and clear | **0.88 / 0.61** | 0.79 / 0.51 |
| blocked share of shots (clear ≤ 1 m) | 0.29 / 0.27 | 0.17 / 0.21 |

Side 1000 (571 s32 only): within 1° both 0.525 / 0.363 at 60–100 / 100–150 m, gun motion
0.24° / 0.49°; shots on nearest at 100–150 m n 660, hit 0.42 (clear 0.53, both < 1° and clear
0.83); 150–250 m hit 0.08 (n 84). Whole probe: hit/shell 0.144, reserve emptied 0.92, first empty
8.7 s.

Trigger and reserve (side 500): p_fire aligned < 5° & < 40 m 0.96 vs 0.59, off-axis ≥ 20° 0.112
vs 0.050, first empty 8.2 vs 13.5 s, turret < 5° 0.49 vs 0.54, hit/shell 0.340 vs 0.387.

- E5 placement criterion read at save 32: motion < 1.2° **and** within 1° > 0.25 at 60–100 m —
  **met** (0.30°, 0.321). Formal decision stays at save 36.
- The still, well-laid gun converts better when the path is clear; the overall hit per shot on
  the nearest is not higher because more shots go into terrain (blocked 0.29 vs 0.17) and the
  off-axis trigger is doubled.
