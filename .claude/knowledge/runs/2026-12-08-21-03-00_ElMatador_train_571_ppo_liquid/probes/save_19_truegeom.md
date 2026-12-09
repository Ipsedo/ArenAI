# 571 save_19 vs 570 save_19 — true-geometry probe (E5 early read)

Launch authorised by the developer (G7, 2026-12-09, « Oui, les deux »). Throw-away build B (inputs
late as trained, `aim_geometry` / `wreck_sightings` on the true pose through a thread-local
`diag_set_true_pose` in `JoltItem::get_model_matrix`), one worktree per commit: `b38d906d` (571,
cubic response) and `2a399c9b` (570). Builds 14:29–14:33, probes 14:33–14:41, GPU shared with
the 571 training. Exports `outputs/train_57{1,0}_ppo_liquid/probes/save_19_side500_truegeom`
(side 500, 8 episodes, sampled actions, shells 10 / 2 / 30). Index ≈ 515 k (571, bins 0–1;
bin 2 at 583 k) and ≈ 515 k (570, bins 0–2 open). Scripts `aim_error_in_window.py`,
`hit_like_for_like.py`, `probe_metrics.analyze`.

Rule written before (E5, plan `2026-12-08_cubic-aim-response.md`; decisive at save 36): confirmed
if gun yaw motion < 1.2° per decision **and** both errors within 1° > 0.25 at 60–100 m; refuted if
motion ≥ 2° and within 1° ≤ 0.15.

| side 500, 60–100 m unless stated | 570 s19 | 571 s19 | 570 s36 (ref.) |
|---|---|---|---|
| gun yaw motion per decision, median | 3.25° | **0.34°** | 2.45° |
| both errors within 1° | 0.089 | **0.154** | 0.127 |
| median \|yaw\| / \|pitch\| in the window | 1.97° / 1.55° | 1.78° / **1.05°** | 1.76° / 1.29° |
| decisions with nearest in the 5° window | **0.339** | 0.199 | 0.290 |
| hit, shots on nearest 0–60 / 60–100 / 100–150 m | 0.66 / 0.47 / 0.23 | **0.73 / 0.58 / 0.27** | 0.74 / 0.52 / 0.33 |
| hit, both < 1° and clear path, 60–100 m | 0.72 ± 0.03 | **0.84 ± 0.03** | 0.79 ± 0.03 |
| shots on nearest (8 ep.) | **2642** | 1362 | 2279 |
| turret < 5° of a target (all decisions) | **0.53** | 0.42 | — |
| p_fire aligned < 5° & < 40 m / off-axis ≥ 20° | 0.78 / **0.055** | **0.97** / 0.115 | — |
| hit/shell, all shells | **0.37** | 0.32 | — |
| reserve emptied / first empty, median | **0.64 / 11.6 s** | 0.76 / 5.4 s | — |
| tank life, median | **42 s** | 23 s | — |
| H canon_x / canon_y | −0.62 / −0.81 | −0.71 / −0.99 | — |

- **Gun settles**: yaw motion ÷ 10 (0.34° vs 3.25° per decision, every band < 1.2° under 150 m).
  The mechanism of the plan holds at save 19.
- **Placement not tighter in yaw**: median |yaw| 1.78° vs 1.97° (sd 0.17 / 0.03); pitch tighter
  (1.05° vs 1.55°). Within 1° both: 0.154 — under the E5 confirm threshold (0.25), at the refute
  bound (0.15). Motion criterion met, placement criterion not: **between** on the save-36 rule
  read early.
- Per shot on the nearest: hit + 0.07 / + 0.11 / + 0.04 at 0–60 / 60–100 / 100–150 m; at equal
  error and clear path + 0.12 at 60–100 m (beyond 3 se). A still gun pays per shot.
- But: half the shots on the nearest, nearest in the window on 0.20 vs 0.34 of decisions,
  turret < 5° 0.42 vs 0.53 — the gun reaches targets less (slow acquisition: a large rate needs
  $|a| \to 1$). Off-axis trigger doubled (0.115 vs 0.055): the reserve empties in 5.4 s vs 11.6 s,
  overall hit/shell 0.32 vs 0.37. Tanks die sooner (23 vs 42 s).
- Different curriculum stage (571 one bin behind) ⟹ the acquisition / off-axis gap may be stage,
  not response; not separable on this save.
- `servo_near_target.py` gains not read: the script assumes a linear command (gain on
  $\tanh\mu$, 571 applies $\tanh^3\mu$).
