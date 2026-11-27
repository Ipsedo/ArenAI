# 557 save_14 — far target: seen or not stopped? (2026-11-27)

Probe `--features --sightings` (new export: panorama mask probabilities + per-enemy bearing, distance, line-of-sight
visibility), side 1000, 4 episodes, stochastic, s14 and s0 (untrained floor). Binary `build/` rebuilt at `ac48becb`
(inference code = run code). Script `.claude/skills/rl-hypothesis/scripts/seen_vs_stop.py`, exports in
`outputs/train_557_ppo_liquid/probes/seen_vs_stop/`. Target = nearest enemy visible (line of sight) within ±39.5° of
the axis; control = no living enemy within 45°. Linear decoders, 5-fold CV grouped by tank-episode.

| stage, by distance (m) | 0-60 | 60-100 | 100-200 | 200-400 | s0 floor |
|---|---|---|---|---|---|
| 1 panorama AUC, target column vs empty columns | 0.94 | 0.93 | 0.85 | 0.78 | 0.52-0.56 |
| 2 presence decoded from panorama probabilities | 0.92 | 0.89 | 0.77 | 0.71 | 0.48-0.53 |
| 2 presence decoded from LTC (cell output) | 0.90 | 0.77 | 0.61 | 0.45 | 0.49-0.55 |
| 2 presence decoded from main-view CNN | 0.87 | 0.72 | 0.52 | 0.43 | 0.48-0.53 |
| 2b side (left/right) from LTC | 0.91 | 0.80 | 0.62 | 0.54 | 0.50-0.63 |
| 3 turret stops (< 3°/decision) with target < 5° of axis | 0.74 | 0.55 | 0.10 | 0.02 | empty: 0.03 |
| 3 slew median °/decision | 1.4 | 2.5 | 11.2 | 11.9 | empty: 11.8 |
| 3 p_fire with target < 5° of axis | 0.73 | 0.51 | 0.08 | 0.04 | |

## Reading

- The main-view CNN (trained by policy gradient only) does not represent a visible target beyond 100 m (0.52, chance).
- The panorama (mask-supervised, detached) does: 0.85 / 0.78 per column, 0.77 / 0.71 decoded; its probabilities are low
  (median 0.14 / 0.07 at the target column).
- The cell drops it: LTC 0.61 / 0.45 while its own panorama input gives 0.77 / 0.71. The information reaches the decision
  layer's input and is not used.
- The turret behaves on an on-axis far target exactly as with no enemy (slew 11-12°/decision, stop 0.02-0.10).
- Elevation at range cannot come from the panorama (rows averaged) and the main CNN is blind there: far elevation is
  unlearnable as long as the main CNN does not see far targets.
- Not a reward-economy cause: aligned far shots hit 0.27-0.35 (`save_14.md`), they are just never produced.

## Benches A and C (2026-11-27, Samuel chose A and C; B pointer oracle not run)

**C — panorama encoder at range** (`bench_panorama_far.py`, labelled panoramas of 2026-11-25, 19 200 panoramas, test
resets unseen, 14 epochs, 2 seeds; AUC per column at 0-60 / 60-100 / 100-200 / 200-400 m): 557 s14 encoder 0.935 / 0.926
/ 0.861 / 0.757 (matches the in-run probe 0.85 / 0.78: column alignment checked); same architecture retrained
0.93 / 0.94 / 0.87-0.88 / 0.75-0.76; first block stride 1 0.89-0.91 / 0.78-0.81; wide 32/64/128 0.89 / 0.78-0.79; wide +
stride 1 0.91 / 0.82. The run's encoder is at its architecture's ceiling; best variant +0.05 / +0.07 at range. Far
tanks are sub-pixel in the 32-px panorama height (0.7° at 200 m vs 0.875°/px): resolution, not training, bounds it.

**A — supervised main-view map injected into a policy-gradient head** (`bench_view_map_injection.py`, 551 s20
forced-zoom frames of 2026-11-23 — pre-hatching renders, map trained then on them (block 4, 8×16, footprint), test
episode unseen; task = side of the nearest visible enemy, linear head by REINFORCE, σ 0.36, advantage SNR ρ; 2 seeds;
0-60 / 60-100 / 100-200 / 200-400 m):

| input (frozen) | supervised AUC | PG ρ 0.05 | PG ρ 0.02 |
|---|---|---|---|
| supervised map 8×16 (128) | 0.92 / 0.94 / **0.88** / **0.80** | 0.71-0.74 / **0.80** / **0.71-0.74** / **0.66-0.67** | 0.63-0.67 / **0.74-0.75** / **0.67-0.70** / **0.62-0.65** |
| 557 s14 PG CNN (flat 256) | **0.97** / **0.96** / 0.82 / 0.58 | **0.79-0.80** / 0.75-0.81 / 0.63-0.65 / 0.52-0.53 | 0.63-0.66 / 0.65-0.68 / 0.57-0.59 / 0.51-0.53 |
| untrained CNN | 0.85 / 0.74 / 0.60 / 0.52 | 0.63-0.64 / 0.56-0.58 / 0.52-0.53 / 0.50-0.51 | 0.59-0.60 / 0.54 / 0.50-0.52 / 0.50 |

Reading: beyond 100 m a detached supervised map is learnable by a weak PG signal (+0.07-0.10 at 100-200 m, +0.13-0.15 at
200-400 m over the run's CNN); under 60 m the PG CNN is better ⟹ an added input, not a replacement. Caveats: frames from
551 renders read by 557's CNN; linear head on frozen inputs, not through the liquid cell (which drops the panorama at
range, stage 2). The removed 552 presence head was an auxiliary loss on the PG CNN, not a detached map: this bench is
new evidence on a different design, not on 552's.
