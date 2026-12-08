# Run 570, save_36 — why no far hits; panorama reach re-measured (side 500)

| field | value |
|---|---|
| save | save_36 (≈ 985 k) |
| binary | `build/arenai_agent/arenai_agent_probe` at `3f813b7e` (clang-format diff only vs `37d5f521`) |
| data | shots of probes `save_36_side500` (4 ep.) + `save_36_side500_ep8_feat` (8 ep.), 9 320 shots; decisions of `save_36_side500_ep8_feat`; dense export `probes/pano36/s36` (8 ep., `--panoramas --frames_every 3`, 48 882 panoramas, `--panorama_features`) |
| question | the developer: « pourquoi ne touche-t-il pas de loin ? pourquoi ne se sert-il pas du panorama de loin ? » |

## Far engagement (armed decisions, step ≥ 10, nearest living enemy)

| nearest distance | share of armed | median \|yaw\| (°) | nearest within 5° | nearest within 1° | p_fire |
|---|---|---|---|---|---|
| 0–60 m | 0.21 | 68 | 0.25 | 0.075 | 0.28 |
| 60–100 m | 0.44 | 79 | 0.16 | 0.050 | 0.21 |
| 100–150 m | 0.26 | 99 | 0.084 | 0.026 | 0.094 |
| 150–200 m | 0.09 | 117 | 0.013 | 0.005 | 0.031 |

Hit/shell by distance of the best-aligned target and line-of-sight angle at fire (no ballistic drop, no lead in `best_angle`):

| distance | < 0.5° | 0.5–1° | 1–2° | 2–5° | > 5° |
|---|---|---|---|---|---|
| 0–50 m | 0.70 | 0.83 | 0.75 | 0.71 | 0.55 |
| 50–100 m | 0.64 | 0.60 | 0.59 | 0.51 | 0.19 |
| 100–150 m | 0.34 | 0.36 | 0.36 | 0.27 | 0.08 |
| 150–200 m | 0.36 | 0.36 | 0.37 | 0.24 | 0.03 |

Shots whose best-aligned target is beyond 150 m have a closer enemy on 95–100 %; shots aligned in yaw (< 1°) on the nearest enemy beyond 150 m: 3.

Reading: far enemies sit off the main view (median bearing 99–117°), the turret is not turned to them, the trigger stays low ⟹ far engagements are not produced. When produced, aligned far shots hit 0.34–0.45 vs 0.64–0.83 under 100 m (557 s14: 0.27–0.35). Elevation error at fire for yaw-aligned shots: IQR 1.8° at every distance, vs a target half-height ≈ 0.5° at 150 m.

## Panorama reach re-measured — correction of `save_36_panorama.md`

Linear decoder (Adam, 300 steps, L2 1e-3), leave-one-episode-out, side of the nearest enemy |yaw| 30–150°, step ≥ 10, dense export:

| band | n | AUC | per-episode range |
|---|---|---|---|
| 0–60 m | 6 613 | 0.782 | 0.62–0.86 |
| 60–100 m | 32 009 | 0.692 | 0.38–0.83 |
| 100–200 m | 34 539 | **0.656** | 0.45–0.88 |
| 200–400 m | 1 440 | 0.573 | unreliable |

`panorama_bearing_decoding.py` (`seen_vs_stop.cv_auc`: plain gradient descent lr 0.3, 300 steps, cap 6 000 / class, folds by tank-episode) gave 0.761 / 0.668 / 0.550 on the 8-episode probe: it agrees under 100 m and is 0.10 lower at 100–200 m ⟹ likely under-fitted there. The « not beyond 100 m » verdict of `save_36_panorama.md` and of s4 (0.530) is decoder-dependent: the reach is graded (0.78 → 0.69 → 0.66), not a cliff at 100 m. Not re-run on s4 with this decoder.

## Bench: fresh encoder supervised on the s36 panoramas (`bench_panorama_supervised_reach.py`)

Same architecture, BCE on the side label, train episodes 0–5, test 6–7, 15 epochs, 2 seeds: AUC 0.60–0.67 / 0.56–0.62 / 0.55–0.59 / 0.58–0.59, train loss → 0.002. **Invalid**: it fails the known case (under 60 m it is below the run's own encoder, 0.78; benches of 2026-11-27 reached 0.93) — it memorises 6 episodes. Pixels vs signal stays undecided. A valid version needs many independent scenes (the 11-27 bench used 600 resets).
