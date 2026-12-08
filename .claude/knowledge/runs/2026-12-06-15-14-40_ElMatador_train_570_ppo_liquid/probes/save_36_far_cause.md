# Run 570, save_36 / save_56 — why no far aim and no far fire: candidate causal chain (side 500)

| field | value |
|---|---|
| saves | save_36 (≈ 985 k; exports `save_36_side500_ep8_feat` + `save_36_side500`, 12 ep., 9 320 shots), save_56 (≈ 1513 k; `save_56_side500`, 4 ep., 3 049 shots) |
| rules | train rules, stochastic, 32 tanks; existing exports, no launch |
| scripts | `.claude/skills/rl-hypothesis/scripts/trigger_vs_hit.py`, `far_miss_decomposition.py` |
| question | the developer, 2026-12-08: « donc cherchons la cause alors » (after the nearest-enemy potential was not retained, [note](save_36_nearest_potential.md)) |

## 1. The trigger tracks the hit probability (cell = distance of the best-aligned target × its angle)

p_fire on armed decisions / hit per shell of the shots fired there, s36:

| target | < 0.5° | 0.5–1° | 1–2° | 2–5° | > 5° |
|---|---|---|---|---|---|
| 0–60 m | 0.84 / 0.77 | 0.76 / 0.73 | 0.76 / 0.71 | 0.62 / 0.68 | 0.15 / 0.44 |
| 60–100 m | 0.70 / 0.60 | 0.66 / 0.58 | 0.60 / 0.56 | 0.44 / 0.46 | 0.08 / 0.16 |
| 100–150 m | 0.45 / 0.34 | 0.39 / 0.36 | 0.38 / 0.36 | 0.22 / 0.27 | 0.05 / 0.08 |
| 150–250 m | 0.27 / 0.34 | 0.25 / 0.33 | 0.21 / 0.33 | 0.12 / 0.21 | 0.05 / 0.04 |

Rank correlation of p_fire with hit/shell over the 20 cells: 0.93 (s56, 17 cells with ≥ 40 shots: 0.89). The trigger is not blind to far targets: it fires as often as it hits.

## 2. Shell economy (2 shells per hit ⟹ break-even 0.5 hit/shell, structural)

Net shells per shot $= 2\,h - 1$ ($h$ hit/shell), all shots by distance of the best-aligned target, s36 (s56): 0–60 m +0.34 (+0.27), 60–100 m −0.03 (−0.05), 100–150 m −0.43 (−0.40), 150–250 m −0.63 (−0.55). Even aligned < 0.5° a shot beyond 100 m returns 0.68 shell for 1 spent.

## 3. The gun does not settle on an aligned target

Armed decisions aligned < 2° on the best target, s36 (s56):

| target | gun yaw motion per decision (median) | gun elevation motion | sd of tanh(μ) yaw / elevation | sd of the exploration noise yaw / elevation |
|---|---|---|---|---|
| 0–60 m | 1.59° (0.95°) | 1.02° (0.57°) | 0.41 / 0.42 | 0.05 / 0.07 |
| 60–100 m | 1.35° (0.92°) | 0.87° (0.64°) | 0.40 / 0.46 | 0.06 / 0.08 |
| 100–150 m | 1.50° (1.38°) | 0.89° (0.81°) | 0.38 / 0.49 | 0.10 / 0.10 |
| 150–250 m | 2.09° (1.64°) | 1.04° (0.92°) | 0.34 / 0.47 | 0.15 / 0.15 |

Full scale of the command: turret π rad/s = 18° per decision (0.1 s), gun 0.4 × = 7.2° per decision. The motion comes from the policy mean (sd 0.34–0.49 of full scale while aligned), not from the sampling noise (0.05–0.15). Over fire decisions on the nearest (|yaw| < 1°): median relative motion 1.15–1.38° yaw, ≈ 1° elevation at every distance; both < 0.3° on 5 / 410, 17 / 613, 5 / 148 shots. Elevation error at fire IQR 1.7–1.9° at every distance.

## 4. Instrument that failed

`far_miss_decomposition.py`: elevation error at the fire decision (`fire_pitch` + ballistic drop) does **not** predict the hit (100–150 m: 0.30–0.58 in every bin from −9° to +9°; 0.36 inside |yaw| < 1°, |e| < 0.5°), nor does the relative lateral speed. Not validated on a known case ⟹ the bias / spread split of the elevation error is undecided. Consistent with the gun moving ≈ 1° during the fire decision (the error at the decision is stale), not proven.

## Candidate chain (each link an indicator under train rules; link a → b not yet validated)

a. aligned, the gun keeps moving 1–2° per decision (policy mean) at every distance;
b. a constant angular error against a target whose angular size falls as 1/d ⟹ hit/shell of an aligned shot 0.77 → 0.60 → 0.34 → 0.34;
c. the trigger tracks the hit probability (0.93);
d. beyond ≈ 100 m a shot loses shells (2h − 1 < 0);
e. no far shots ⟹ the events give no credit for turning to a far enemy (credit ≤ 0 at 100–150 m, [note](save_36_nearest_potential.md)), and the potential weighs 1.5 %.

Prior knowledge agreeing: oracle of 2026-11-12 (older code, tolerance 1°): hit/shell of an aligned shot 0.36–0.42 at 100–200 m, 0.09–0.15 beyond 200 m — the agent at 100–150 m (0.34–0.36) is at the level of a 1°-tolerance oracle.

Discriminating evaluator for a → b (launch ⟹ G7): oracle probe on the current code with tolerance 0.3° vs 1°. If precision is the cause: hit/shell at 100–150 m ≥ 0.7 at 0.3° and ≈ 0.35–0.45 at 1°. If not (target motion, flight time, hit box): both ≈ 0.35–0.45.

## 5. Oracle probes (2026-12-08 08:53–08:55, G7 authorised by the developer)

`build/arenai_agent/arenai_agent_probe` at `3f813b7e` (clang-format-only diff vs `37d5f521`), `--oracle --oracle_tolerance 1 | 0.3`, save_36, side 500, 4 episodes each, stochastic policy for movement and zoom, economy 10 / 2 / 30, CUDA shared with training 570; exports `save_36_side500_oracle_tol{1,0.3}`. The oracle servoes on the nearest living enemy whatever the terrain (gain 0.3, drop compensated, no lead) and fires under the tolerance.

Rule written before: precision is the cause ⟹ hit/shell at 100–150 m ≥ 0.7 at 0.3° and ≈ 0.35–0.45 at 1°; otherwise both ≈ 0.35–0.45.

| nearest = target | policy s36 | oracle 1° | oracle 0.3° |
|---|---|---|---|
| 0–60 m | 0.669 | 0.787 | 0.892 |
| 60–100 m | 0.487 | 0.640 | 0.742 |
| 100–150 m | 0.334 | 0.364 | 0.393 |
| 150–250 m | – (n 13) | 0.229 | 0.321 |

Oracle 0.3° at fire: error 0.15° yaw / 0.12° elevation, gun motion 0.06° / 0.17° per decision. **Rule as written: not met (0.393 both ≈ 0.35–0.45).** But the misses are not near misses: 76–81 % of the oracle's missed shells land before 0.6 × the expected flight time (median flight 0.2 s for 0.49 s expected at 100–150 m; closest approach to an enemy 74 m) ⟹ the shell is stopped on the way.

## 6. Terrain cuts the line of fire (`fire_line_clearance.py`, height map only, validated on the oracle)

Clearance = min over the low ballistic arc (gun pivot at ground + 4.5 m → target chassis at ground + 2.5 m) of arc − ground.

| nearest = target | oracle 0.3°: path blocked | hit, clearance > 1 m (n) | hit, blocked (n) | policy s36: path blocked | policy hit, clearance > 1 m (n) |
|---|---|---|---|---|---|
| 0–60 m | 0.056 | 0.970 (270) | 0.118 (17) | 0.044 | 0.696 (828) |
| 60–100 m | 0.181 | 0.931 (619) | 0.164 (159) | 0.081 | 0.529 (875) |
| 100–150 m | 0.504 | 0.812 (149) | 0.030 (200) | 0.119 | 0.333 (177) |
| 150–250 m | 0.567 | 0.812 (138) | 0.010 (245) | – | – |

Oracle 1°, clearance > 1 m: 0.934 / 0.906 / 0.826 / 0.608 (n 74 beyond 150 m).

- The instrument separates the oracle's shots (clear 0.81–0.97, blocked 0.01–0.16) ⟹ valid.
- **A still, well-laid gun with a clear path hits 0.81 at 100–250 m**: the game does not cap far hits; the 2026-11-12 reading (« beyond 200 m the game caps at 9–15 %: moving target, flight time ») was the masked share, not a cap.
- **Precision confirmed once the terrain is controlled**: on clear paths the policy hits 0.333 at 100–150 m against 0.812 (0.53 vs 0.93 at 60–100 m, 0.70 vs 0.97 under 60 m). The gap grows with distance (× 1.4 / 1.8 / 2.4).
- The policy rarely fires on a blocked path (0.04–0.12): it sees the masking. Beyond 100 m half of the nearest enemies cannot be reached by a shell (0.50–0.57 of the oracle's shots) ⟹ far-engagement counts on « the nearest enemy » (e.g. nearest < 5° 0.084 at 100–150 m) include unreachable targets.
- The aim potential's sight test (eye to eye, 1.5 m above the pivot on both tanks) is clear on 0.85 of the oracle's 100–150 m shots while the fire path is clear on 0.50: the potential pays for laying on targets the shell cannot reach (weight 1.5 % in 570).

## 7. The servo near the target (armed, nearest within 5° in yaw and elevation)

Slope of the mean command on the error, as a nominal gain per decision (command × full scale / error); instrument validated on the oracle (gain 0.30, R² 1.00).

| | yaw gain | yaw R² | yaw error sign flips per decision | \|yaw error\| median | elevation gain | elevation R² | flips | \|elevation error\| median |
|---|---|---|---|---|---|---|---|---|
| policy s36, 0–60 m | 1.44 | 0.18 | 0.43 | 1.68° | 0.98 | 0.25 | 0.28 | 1.49° |
| policy s36, 60–100 m | 1.33 | 0.16 | 0.41 | 1.57° | 0.99 | 0.26 | 0.35 | 1.18° |
| policy s36, 100–150 m | 0.59 | 0.04 | 0.34 | 1.73° | 0.95 | 0.22 | 0.36 | 1.25° |
| policy s56, 100–150 m | 0.75 | 0.07 | 0.36 | 1.42° | 0.87 | 0.20 | 0.25 | 1.45° |
| oracle 0.3°, 100–150 m | 0.30 | 1.00 | 0.05 | 0.42° | 0.30 | 1.00 | 0.26 | 0.26° |

The policy's command has the right sign but the fine error explains 4–26 % of it; the gun crosses the target every 2–3 decisions and stays at 1.2–1.7° of it at every distance. Why the mean command does not follow the fine error (perception resolution 0.31–0.35° per pixel, control with the 2-decision hinge lag, nothing paying stillness) is **open**.

## Chain after the oracle (replaces the candidate chain above for links a → b)

a. near the target the policy's servo does not settle: error 1.2–1.7° at every distance (oracle 0.2–0.4°);
b. on a clear path this costs more as the target shrinks: hit 0.70 / 0.53 / 0.33 against 0.97 / 0.93 / 0.81 for a settled gun — **validated by the oracle with the terrain controlled**;
c. the trigger tracks the hit probability (0.93);
d. at 2 shells per hit a far shot loses shells (2 × 0.33 − 1 = −0.34; a settled gun would gain +0.62);
e. few far shots ⟹ no event credit for turning to far enemies (lead, not validated), and half of the far nearest enemies are masked by the terrain anyway.

## 8. Is the fine aim error readable in the actor's features? (2026-12-08, existing exports, no launch)

Script `.claude/skills/rl-hypothesis/scripts/fine_error_readout.py resources/heightmap/heightmap6.png <prefix>...` (≈ 15 s for two exports). Exports `save_36_side500_ep8_feat` and `save_4_side500_feat` (`--features`: 128 head inputs = input of the linear `mu` head, then the 256 main-view encoding = CNN output, 128 channels × 1 × 2).

- Population: step ≥ 10, nearest living enemy within 5° in yaw and in pitch of the gun axis, eye-to-eye sight line clear (0.990 of them); 29 900 decisions at s36.
- Readout: ridge regression of the signed error (deg), out-of-fold by tank-episode, λ on an inner group split. `mu` is linear in the head inputs ⟹ a linear readout of the head inputs is exactly what another `mu` weight vector could output; for the main-view encoding a linear readout is a lower bound.
- Rule written before the first reading: head-input yaw RMSE ≤ 0.6° at 100–150 m ⟹ the error is there and the command does not use it (control); ≥ 1.2° (the policy's own aim error, §7) ⟹ it is not there (perception).

| s36, nearest at | n | target | sd | head inputs RMSE (R²) | main-view RMSE (R²) | main-view, 512 random ReLU RMSE (R²) | corr(μ, decoded) | corr(μ, true) |
|---|---|---|---|---|---|---|---|---|
| 0–60 m | 6 053 | yaw | 2.14° | 1.79° (0.30) | 1.86° (0.25) | 1.86° (0.25) | −0.75 | −0.46 |
| 0–60 m | 6 053 | pitch | 1.83° | 1.53° (0.30) | 1.50° (0.33) | 1.52° (0.32) | −0.76 | −0.46 |
| 60–100 m | 8 000 | yaw | 2.00° | 1.48° (0.45) | 1.61° (0.35) | 1.62° (0.34) | −0.62 | −0.45 |
| 60–100 m | 8 000 | pitch | 1.63° | 1.11° (0.54) | 1.20° (0.45) | 1.21° (0.45) | −0.74 | −0.55 |
| 100–150 m | 7 499 | yaw | 2.15° | 1.58° (0.46) | 1.80° (0.30) | 1.81° (0.29) | −0.54 | −0.40 |
| 100–150 m | 7 499 | pitch | 1.52° | 1.19° (0.39) | 1.25° (0.33) | 1.23° (0.35) | −0.74 | −0.55 |
| 150–250 m | 499 (12 tank-episodes) | yaw | 2.60° | 3.01° (−0.34) | 2.48° (0.09) | 2.56° (0.03) | −0.43 | −0.23 |

Controls: `mu_canon_x` from the head inputs R² 1.000 in every cell (rows aligned, solver right); shuffled target R² −0.02…0.00.

Confounds looked at (head inputs, yaw, 60–100 / 100–150 m):

| confound | measurement | result |
|---|---|---|
| label one decision off the image | R² of the yaw one decision earlier / same / later | 0.05 / 0.47 / 0.01 and 0.02 / 0.46 / 0.01 ⟹ aligned within a decision (a sub-decision offset ≤ 1 frame is not excluded) |
| camera parallax (camera at (0, 4, −20) in the gun frame, looking at (0, 0, 100)) | target = angle seen from the camera | R² 0.48 / 0.46 (pitch 0.53 / 0.42) ⟹ unchanged |
| zoom (magnification 2, 0.25 s transition; `p_zoom` 0.70–0.92 in the population) | rows with mean `p_zoom` of the 4 previous decisions > 0.9 | 1.67° (0.39, n 820) / 1.49° (0.47, n 1 860) ⟹ unchanged |
| several tanks in the field (the nearest is not the one represented) | rows with no other living tank within 25° of the gun heading | 1.35° (0.49, n 2 170) / 1.56° (0.40, n 2 354) ⟹ unchanged |

Across saves (pooled 0–250 m, n 8 000 each): s4 (≈ 108 k) yaw 1.82° (0.47), pitch 1.52° (0.43); s36 (≈ 985 k) yaw 1.57° (0.45), pitch 1.34° (0.41). 60–100 m yaw: 1.81° (0.46) → 1.48° (0.45). save_0: 310 decisions in the population, too few — no random-init floor.

Reading:

- **Rule met on the perception side**: at the input of the `mu` head the signed fine yaw error is readable to 1.5–1.6° only at 60–150 m (R² 0.45–0.46; pitch 1.1–1.2°), the level of the policy's own aim error (median 1.2–1.7°, §7). No weight vector of the linear `mu` head can lay the gun finer than what its inputs carry.
- The command uses the readable part: corr(μ, decoded error) −0.54…−0.75 against −0.40…−0.47 with the true error. « The command does not follow the fine error » (§7) is, at least for half of it, « the fine error is not in the head inputs ». Whether the gain on the readable part is right (nominal 1.3–1.4 under 100 m, §7) is not decided here.
- The CNN output carries it no better (R² 0.30–0.35 linear, same through a random ReLU expansion) ⟹ the loss is at or before the CNN output, up to a stronger non-linear readout (not run).
- Not improved by training between s4 and s36: R² 0.47 → 0.45 pooled; the RMSE gain (1.82° → 1.57°) is the narrower error distribution (sd 2.50° → 2.12°).
- Limits: no random-init floor; no case where this readout is shown to read a finely represented visual quantity (positive control missing); the image-level ceiling (is the error readable from the 256 × 128 frame at all, 0.31–0.35°/px unzoomed) is geometric reasoning, not measured — no frame export exists for 570.
- Open, two named sub-causes: (A) the encoder as built (7 stride-2 convolutions down to a 1 × 2 map, 256 values) cannot carry the target position finer than ≈ 1.5° even when trained for it; (B) it can, and the learning signal never shaped it (flat s4 → s36). Discriminating evaluator: export frames (`--frames`, with `--features`) on s36, fit the same CNN architecture from scratch, supervised on the fine error, out-of-fold by tank-episode: RMSE ≥ 1.2° ⟹ A, ≤ 0.6° ⟹ B; it is also the missing positive control. Launch ⟹ G7.
- Indicators under train rules (stochastic, 32 tanks); no game outcome. No remedy proposed (M6).

## 9. Can the encoder as built carry the fine error? Supervised bench on exported frames — undecided (2026-12-08)

Launch authorised by the developer (G7): probe `save_36_side500_ep8_frames` (8 ep., side 500, stochastic, `--features --frames --frames_every 5`, binary of §5, 13:02–13:06, GPU shared with the running training): 20 874 frames, 5 212 in the population of §8 (without the sight test), 190 tank-episodes. Bench `.claude/skills/rl-hypothesis/scripts/fine_error_supervised.py <prefix> --epochs 40` (154 s): networks trained from scratch on (frame → signed yaw, pitch error), mirror augmentation, out-of-fold by tank-episode (≈ 3 500 training frames per fold).

- Rule written before the run, yaw RMSE at 60–150 m: same architecture ≤ 0.6° ⟹ the architecture can, the learning signal never shaped it (B); same ≥ 1.2° and spatial control ≤ 0.6° ⟹ the encoder as built cannot (A); both ≥ 1.2° ⟹ instrument undecided.

| 60–150 m, n 3 395 | yaw RMSE (R²), sd 2.14° | pitch RMSE (R²), sd 1.76° |
|---|---|---|
| actor's CNN architecture, from scratch (7 stride-2 convolutions → 128 × 1 × 2, linear) | 1.72° (0.35) | 1.45° (0.32) |
| spatial control, from scratch (4 stride-2 convolutions → 8 × 16 map, MLP) | 1.64° (0.41) | 1.34° (0.42) |
| trained actor, main-view encoding (ridge, same rows) | 1.71° (0.36) | 1.42° (0.35) |
| trained actor, head inputs (ridge, same rows) | 1.49° (0.51) | 1.39° (0.38) |

Half of the training tank-episodes (`--fraction 0.5`, ≈ 1 750 frames, 70 s): same architecture 1.94° (0.18), spatial control 1.94° (0.17).

- **Third branch of the rule: undecided.** The spatial control, meant as the positive control, does not read the error either (1.64°), and both from-scratch networks double their R² when the frames double (0.18 → 0.35, 0.17 → 0.41) ⟹ the bench is limited by the number of frames, it says nothing on A vs B. §8 is replicated on the new export (head inputs 1.49°, R² 0.51; main-view 1.71°, 0.36).
- What the frames show (8 drawn at 100–137 m, `p_zoom` 0.66–0.91): third-person view, the agent's own tank fills the bottom centre, terrain and tank colours differ from scene to scene, several tanks and wrecks in the field; the target is a ≈ 20 px wide blob (zoomed, ≈ 0.155°/px) ⟹ the frame visibly carries its position far below 1°, the from-scratch failure is a learning-from-3 500-frames limit, not an absence in the image.
- Label ↔ frame alignment not established finer than ≈ 1°: a pinhole projection of the label (camera (0, 4, −20) looking at (0, 0, 100), half field 39.5°, zoom 2) falls on the blob in 5 of 8 frames and 5–8 px beside its centre in 3; the label's yaw is positive for a target left of centre. No offset in time: the readable target is the label of the same decision (R² falls from 0.51 to 0.38 / 0.22 when 17 % / 33 % of the previous decision's yaw is mixed in).
- Positive control run the same day (launch authorised, `--arms crop`, 72 s): a small CNN from scratch on the 96 × 96 centre of the frame at full resolution (rows 16–112, columns 80–176) reads the yaw to 1.42° (R² 0.56) and the pitch to 1.24° (0.50) at 60–150 m — the best reader of the bench, still above 1.2°, and 1.79° (0.30) on half of the frames ⟹ also limited by the number of frames; not a valid positive control at 3 500 frames.
- Frame and label are simultaneous by the code: `TrainTankEnvironment::step` renders once after the action-repeat window and `VulkanOffscreenRenderer::draw_and_get_frame` waits for the fence of the slot it just submitted (no render of latency); `aim_geometry` is read on the same physics state.
- In the population the error is re-drawn almost every decision: on continuous sequences (same target, 0.973 of the 60–150 m rows of `save_36_side500_ep8_feat`) sd(yaw_t − yaw_{t−1}) 2.54°, corr(yaw_t, yaw_{t−1}) 0.35, for an error sd of 2.05°.
- Lead, existing export, not an established cause: the true yaw error of consecutive decisions in the population (60–150 m) has autocorrelation +0.32 / +0.15 / +0.51 / +0.26 / +0.29 at lags 1 / 2 / 3 / 5 / 10 decisions ⟹ two components, an oscillation of period ≈ 3 decisions (0.3 s) and an offset that persists over 1 s. Mean command there: sd of tanh(μ canon_x) 0.317 of full scale (5.7°/decision asked) against 0.072 for the sampling noise (median σ 0.048) ⟹ the swing comes from the mean. Which component costs the hits is not measured.
- Next instrument, not run: the same bench on ≈ 10 × the frames (every frame, more episodes; every from-scratch reader gains ≈ 0.2–0.26 of R² per doubling). Launch ⟹ G7.
- Indicators under train rules; no game outcome. No remedy proposed (M6).

## 10. « Et si la résolution était trop faible ? » (the developer, 2026-12-08) — zoom forced on / off: confounded, not decided

Geometry from the code (`view::DEFAULT_FOV` π/4 vertical, 256 × 128, `ZOOM_MAGNIFICATION` 2 on the tangent): 1 px = 0.37° without zoom, 0.19° zoomed (quantisation RMS 0.11° / 0.05°). An ≈ 8 m target at 100–150 m spans 2.7–3.8° = 15–21 px zoomed (≈ 20 px measured on the frames of §9). The oracle at a 1° tolerance hits 0.83 on a clear path at 100–150 m (§6); the policy lays and reads at ≈ 1.5° (§7, §8) = 8 px zoomed, 14–28 × the quantisation ⟹ the pixel grid itself is not what bounds the 1.5°.

Launch authorised by the developer (G7): probes `save_36_side500_ep8_zoomon` / `_zoomoff` (8 ep. each, side 500, stochastic, `--zoom on|off --features`, binary of §5; 13:25–13:34, 9 min against 5 announced, GPU shared at 92 %). Rule written before: resolution is the limit if the aim error in degrees and the readout error are ≈ 2 × smaller zoomed (≥ 1.5 ×) and the clear-path hit at 100–150 m rises; not the limit if equal in degrees. Scripts: `aim_error_in_window.py`, `fine_error_readout.py`, `fire_line_clearance.py`.

| | policy's own zoom (`_frames`, mean `p_zoom` 0.85) | zoom forced on | zoom forced off |
|---|---|---|---|
| kill reward / hits / shells fired per episode | 14–21 / 265–317 / 725–853 | 10–18 / 232–343 / 706–884 | 0–6 / 29–108 / 360–497 |
| nearest within 5° (yaw and pitch), share of decisions, 0–60 / 60–100 / 100–150 m | 0.428 / 0.283 / 0.163 | 0.448 / 0.341 / 0.200 | 0.123 / 0.101 / 0.029 |
| median \|yaw\| in that window | 1.55° / 1.54° / 1.52° | 1.62° / 1.43° / 1.52° | 2.09° / 2.08° / 2.29° |
| median \|pitch\| in that window | 1.45° / 1.09° / 1.18° | 1.39° / 1.13° / 1.16° | 3.16° / 2.81° / 3.48° |
| signed pitch, nearest within 5° in yaw (median, IQR) | – | +0.09° (−1.17…+1.40) | +7.09° (+4.08…+14.44) |
| head-input readout of the yaw, RMSE (R²), 60–100 m | 1.44° (0.53) | 1.30° (0.57) | 2.06° (0.36) |
| hit/shell, clear path, 0–60 / 60–100 / 100–150 m | 0.696 / 0.529 / 0.333 (§6) | 0.709 / 0.556 / 0.295 (n 110) | 0.346 / 0.167 / 0.250 (n 16) |

- **Zoom forced on = the policy's own zoom** on every line (aim error 1.52° vs 1.52° at 100–150 m) ⟹ its unzoomed moments (≈ 15 % of decisions) cost nothing measurable.
- **Zoom forced off: the aim collapses, by more than a factor 2 and not as a resolution loss.** With the target within 5° in yaw the gun sits 7° under it in elevation (median, IQR 4–14°) and the share of decisions on target falls 3–7 ×: the policy has learned to lay the gun in the zoomed view only (it zooms on 0.70–0.92 of the decisions near a target), and the unzoomed view puts it out of its distribution. The zoom-off arm therefore does not isolate the resolution: **rule not applicable, hypothesis not decided by this test.** Predictable: §8 had found no unzoomed decision in the population (n 0).
- What stands: the policy aims only at its finest pixel (0.19°), chosen by itself (no reward on the zoom), and there it still reads at 8 px. Whether more pixels would let the encoder read finer cannot be seen at inference (vision size is compile-time, the encoder is trained at 256 × 128).
- Lead, not measured: the gun 7° low with the zoom off resembles the « canon bas » of deterministic play (match s56) — zoom state in those decisions not looked at.
- Isolating evaluator, not run: on exported zoomed frames, the supervised readers of §9 at native resolution against the same frames down-sampled by 2 (same framing, half the pixels) — the reading degrades ⟹ pixels are on the steep part, resolution is a lever; equal ⟹ it is not. Needs the larger export (the readers are frame-limited at 3 500). Launch ⟹ G7.
- Indicators under train rules; no game outcome. No remedy proposed (M6).

## 11. Resolution isolated, and the encoder trained for the fine error — large export (2026-12-08)

Launch authorised by the developer (G7): probe `save_36_side500_ep16_allframes` (16 ep., side 500, stochastic, `--features --frames --frames_every 1`, binary of §5, 13:45–13:56, 28 GB, GPU shared): 289 487 frames, 76 196 in the population of §9, 378 tank-episodes. Bench `fine_error_supervised.py <prefix> --epochs 15 --folds 2 --arms same,same_half,crop,crop_half` (828 s; ≈ 55 000 training frames per fold, 27 297 test frames). `_half` = the same network on the frame averaged over 2 × 2 blocks and repeated back to 128 × 256: same framing, half the pixels per side (the pixel density of the unzoomed view on the zoomed framing).

- Resolution rule, written before the run: `_half` RMSE ≥ 1.25 × native on a reader that reads ≤ 1.2° ⟹ resolution is a lever; within 10 % ⟹ it is not.
- Encoder rule of §9: same architecture ≤ 0.6° ⟹ it can; ≥ 1.2° ⟹ it cannot or undecided.

| 60–150 m, n 19 492 | yaw RMSE (R²), sd 2.08° | pitch RMSE (R²), sd 1.69° |
|---|---|---|
| actor's CNN architecture, from scratch, native | 0.88° (0.82) | 0.80° (0.78) |
| actor's CNN architecture, from scratch, half resolution | 0.93° (0.80) | 0.88° (0.73) |
| centre crop control, native | 0.95° (0.79) | 0.77° (0.79) |
| centre crop control, half resolution | 0.95° (0.79) | 0.82° (0.76) |
| trained actor, main-view encoding (ridge, same rows) | 1.62° (0.39) | 1.34° (0.37) |
| trained actor, head inputs (ridge, same rows) | 1.44° (0.52) | 1.36° (0.35) |

Per fold, yaw, all distances: same 0.92 / 0.93, same half 0.94 / 1.01, crop 0.97 / 1.02, crop half 0.98 / 1.04. By band (same, native, yaw): 1.01° / 0.84° / 0.96° at 0–60 / 60–100 / 100–150 m.

- **Resolution: not a lever, by the rule.** Halving the pixels per side changes the reading by × 1.06 (yaw) and × 1.10 (pitch) on the actor's architecture, × 1.00 and × 1.06 on the crop control — all within 10 %, on readers at 0.88–0.95°. The reading is on the flat part of the resolution curve between half and native; the test halves, it does not double.
- **The encoder as built reads twice finer when trained for it**: 0.88° (R² 0.82) from scratch on 55 000 frames against 1.62° (0.39) at the trained actor's CNN output and 1.44° at its head inputs, same rows. With §8 (flat from s4 to s36, R² 0.47 → 0.45) ⟹ between 1.5° and 0.9° the bound is not the frame, not the resolution, not the architecture: the learning signal has not shaped the encoder to what it can carry. The §9 thresholds are met on neither side (0.6° < 0.88° < 1.2°): below 0.9° nothing is decided.
- All four readers stop at 0.88–0.95° whatever the architecture and the resolution (3 500 frames: 1.42–1.72°) ⟹ a common floor of unknown origin near 0.9° (label vs visible centre of the target, zoom level unknown to the reader, or frames still too few); not investigated. A reading at 0.9° RMSE is not shown to be enough to hit: the oracle fires under 1° of error (§5).
- Instrument now validated in one direction: a reader can pull the label out of the frame (R² 0.8), so label and frame are aligned to better than 1°.
- Indicators under train rules; no game outcome. No remedy proposed (M6); next measurement of the problem: what the learning signal credits for a fine correction near the target.

## 12. What the learning signal credits for a fine correction — and what the hit really depends on (2026-12-08, existing exports, no launch)

Script `.claude/skills/rl-hypothesis/scripts/fine_correction_credit.py <prefix> <save folder>` (≈ 2 s) on `save_36_side500_ep16_allframes` (16 ep., 289 487 decisions, 76 055 in the window « nearest within 5° in yaw and pitch », 5 021 shots on the nearest) and on the oracle export `save_36_side500_oracle_tol1`. Credits in units of $\sigma_R$ = 3.11; sd of the GAE on armed decisions 0.238.

**A. The aim error at the fire decision barely predicts the hit.** Hit/shell by \|yaw\| at the fire decision (other axis < 5°):

| target at | 0–0.5° | 0.5–1° | 1–2° | 2–3° | 3–5° | 5–10° |
|---|---|---|---|---|---|---|
| 0–60 m | 0.80 | 0.75 | 0.73 | 0.67 | 0.67 | 0.53 |
| 60–100 m | 0.54 | 0.57 | 0.51 | 0.53 | 0.46 | 0.26 |
| 100–150 m | 0.36 | 0.35 | 0.38 | 0.18 | 0.17 | – |

Same flatness against the yaw one decision later and against \|pitch + drop\| under 2°. Like for like with the oracle (both errors < 1° at the fire decision, fire path clear by > 1 m; ad hoc cross with the clearance of `fire_line_clearance.py`, not in a committed script): policy 0.848 (n 221) / 0.627 (n 463) / 0.573 (n 48) against oracle 0.934 / 0.906 / 0.826 at 0–60 / 60–100 / 100–150 m ⟹ **at equal measured aim error the policy still loses 0.28 of hit at 60–100 m.** Not the target's lateral speed (hit 0.67 / 0.61 / 0.61 at 0–1 / 1–3 / 3–6 m/s) nor the shooter's speed (0.64 / 0.65 / 0.64), same ad hoc reading.

**E. The hit depends on the gun command of the fire decision itself.** (Command full scale = 6°/frame in yaw, 2.4°/frame in elevation. The first version of this section said the shell leaves after the decision's command is applied: wrong, see the correction at the end of the note.) Shots with both errors < 1° at the fire decision, hit/shell by \|sampled command\| (share of full scale):

| target at | n | median \|command\| yaw / pitch | yaw command 0–0.1 / 0.1–0.3 / 0.3–0.6 / > 0.6 | pitch command, same cuts | both commands < 0.15 |
|---|---|---|---|---|---|
| 0–60 m | 238 | 0.25 / 0.33 | 0.81 / 0.84 / 0.86 / 0.74 | 0.86 / 0.86 / 0.83 / 0.76 | 0.84 (n 22) |
| 60–100 m | 551 | 0.22 / 0.32 | 0.64 / 0.62 / 0.56 / 0.44 | 0.71 / 0.60 / 0.51 / 0.60 | 0.77 (n 76) |
| 100–150 m | 102 | 0.20 / 0.47 | 0.56 / 0.39 / 0.23 / – | – / 0.53 / 0.37 / 0.35 | – (n 4) |

The oracle fires with commands 0.00 / 0.01. The policy fires while asking for a median 1.3°/frame in yaw and 0.8–1.1°/frame in elevation; with both commands small its well-aimed shots hit 0.77 at 60–100 m (0.59 over all of them; oracle 0.64 with 26 % of blocked paths, 0.906 on clear ones). The measured motion of the error over the fire decision predicts the hit less than the command does (0.62 / 0.62 / 0.57 / 0.53 by yaw-error change 0–0.5 / 0.5–1.5 / 1.5–3 / > 3°) ⟹ **lead, causality not isolated**: the command may displace the shell, or mark a decision where the policy misreads the error (§8) and corrects hard while firing.

**B. The return slopes toward the target.** Event λ-return of armed decisions by \|yaw\| 0–0.5° → 3–5°: 0.462 → 0.365 (0–60 m), 0.368 → 0.295 (60–100 m), 0.154 → 0.113 (100–150 m): −0.13 / −0.09 / −0.05 sd of GAE per degree. The critic's value follows at 60–150 m (−0.07 / −0.06 per degree), not under 60 m (+0.00).

**C–D. Credit of the exploration noise.** One σ of yaw noise toward the target changes \|yaw\| one decision later by −0.05…−0.34° in the window (−0.8…−1.2° at 5–45°; median σ 0.048). corr(noise toward the target, GAE + F), every decision of the window: 60–100 m +0.014 / −0.016 / +0.023 / +0.014 / +0.022 at 0–0.5 / 0.5–1 / 1–2 / 2–3 / 3–5° (se 0.010–0.013); 100–150 m −0.005 / −0.037 / +0.001 / +0.006 / +0.046 (se 0.014–0.018); 0–60 m +0.012 / +0.005 / −0.007 / +0.028 / −0.009. Reference at 5–15 / 15–45°, where the turret did learn: +0.011 / −0.003 (60–100 m), +0.026 / +0.021 (100–150 m). Pitch: every cell within ± 2 se of 0. The shaping alone points the right way (+0.06…+0.11 at 1–5°) at 1.5 % of the weight. At fire decisions (nearest within 3°), the noise that shrinks the command: +0.022 (yaw) / +0.016 (pitch) at 60–100 m (se 0.021), while −\|command\| itself correlates +0.10…+0.12 with the event return.

Reading:

- The learning signal is not blind to the fine aim: the return falls 0.05–0.13 sd of advantage per degree. What reaches the action noise is ≈ 1–2 % of the advantage's sd per σ of exploration, the order of its standard error on 289 k decisions and the same order as at coarse angles: **neither shown absent nor shown present** — bound \|corr\| ≲ 0.03.
- New link of the chain, a lead: the far-hit deficit at equal aim error goes with the size of the gun command issued in the fire decision (yaw and elevation) — firing while correcting hard. §7 (« the servo does not settle ») and §8 (the head reads the error at 1.5°) fit it; the oracle's still gun is what it lacks.
- Isolating diagnostic, not run (« diagnostic jetable, pas un remède », launch ⟹ G7): oracle substitution per head — `--oracle --oracle_policy_fire` (still gun, the policy's trigger), `--oracle --oracle_policy_yaw`, `--oracle --oracle_policy_pitch` — which head costs the hits at equal trigger.
- Indicators under train rules; no game outcome. No remedy proposed (M6).

## 13. Oracle substitution per head — the gun commands cost the hits, the trigger does not (2026-12-08)

« Diagnostic jetable, pas un remède. » Launch authorised by the developer (G7): probes `save_36_side500_oracle_policy_{fire,yaw,pitch}` (4 ep. each, side 500, `--oracle --oracle_tolerance 1 --oracle_policy_<head>`, binary of §5; 14:46–14:55, 9 min against 6 announced, GPU shared). `policy_fire`: the oracle lays the gun, the policy's sampled trigger fires. `policy_yaw` / `policy_pitch`: the policy's sampled command drives that axis, the oracle drives the other and fires as soon as both errors are under 1° — the same fire criterion as the full oracle, so the shots are at equal measured error by construction. Script `.claude/skills/rl-hypothesis/scripts/hit_like_for_like.py resources/heightmap/heightmap6.png <prefix>...` (it also reproduces the ad hoc cross of §12).

Prediction written before: if the gun command at the shot is the loss, the policy's trigger on the oracle's gun reaches the oracle's hit (0.91 at 60–100 m) and the axis substitutions say which axis; if the hit stays near 0.6 with the policy's trigger, the loss is the moment chosen by the trigger.

Hit/shell, shots on the nearest with both errors < 1° at the fire decision and a fire path clear by > 1 m (n; se 0.010–0.045):

| who drives | 0–60 m | 60–100 m | 100–150 m | 150–250 m | median \|command\| at the shot, yaw / pitch |
|---|---|---|---|---|---|
| oracle gun, oracle trigger (§5) | 0.934 (274) | 0.906 (534) | 0.826 (195) | 0.608 (74) | 0.00 / 0.01 |
| oracle gun, **policy trigger** | 0.943 (314) | 0.874 (503) | 0.728 (147) | 0.660 (169) | 0.00 / 0.01 |
| **policy yaw**, oracle pitch and trigger | 0.958 (306) | 0.791 (719) | 0.584 (303) | 0.488 (123) | 0.20 / 0.01 |
| **policy pitch**, oracle yaw and trigger | 0.971 (275) | 0.803 (731) | 0.539 (362) | 0.385 (195) | 0.01 / 0.33 |
| policy gun, policy trigger (16 ep. export, §12) | 0.848 (221) | 0.627 (463) | 0.573 (48) | – | 0.21 / 0.31 |

- **The trigger is not the loss**: on the oracle's gun the policy's trigger hits 0.874 / 0.728 at 60–100 / 100–150 m (oracle trigger 0.906 / 0.826), and over all its shots it beats the oracle's trigger at range (0.540 vs 0.364 at 100–150 m, 0.337 vs 0.229 beyond) because it fires less on blocked paths (0.17 vs 0.53). Kill reward per episode 32–45 against 14–21 for the full policy (§9 export).
- **Each gun axis driven by the policy costs hits at equal measured aim error** (substitution of one head, same fire criterion ⟹ causal for that head): yaw −0.115 at 60–100 m and −0.24 at 100–150 m; pitch −0.10 and −0.29; nothing under 60 m. The loss grows with distance on both axes.
- Within the yaw substitution, the shots fired with both commands under 0.15 of full scale hit 0.888 (n 291) at 60–100 m and 0.654 (n 114) at 100–150 m against 0.791 / 0.584 overall; within the pitch substitution 0.869 (n 194) and 0.577 (n 71) against 0.803 / 0.539 ⟹ the size of the command at the shot carries the loss at 60–100 m; at 100–150 m a small command does not restore the oracle's 0.826 (state of the gun before the shot, e.g. its angular velocity, not exported).
- Mechanism: **not established** — the first version of this bullet (shell spawned after the command is applied) was a misreading of the code, see the correction at the end of the note.

## Chain after the substitutions (replaces links a–b of the chain after the oracle)

a. near the target the policy keeps issuing large, alternating gun commands (§7: nominal gain 1.3–1.4, sd of tanh μ 0.32 of full scale; §12: period ≈ 3 decisions);
b. it fires while doing so (median command at the shot 0.21 / 0.31); how a gun in motion turns an aim error under 1° into a miss is a candidate, not a measured link (correction below);
c. **causal by substitution**: at equal measured error and a clear path, the policy's yaw command costs 0.12 / 0.24 of hit at 60–100 / 100–150 m and its pitch command 0.10 / 0.29; its trigger costs 0.03 / 0.10;
d. the trigger tracks the hit probability (§1) ⟹ few far shots, each losing shells (§2);
e. upstream, open: why the commands stay large near the target — the head reads the error at 1.5° only (§8) although the encoder's architecture can carry 0.9° (§11), and the credit that reaches the exploration noise is ≈ 1–2 % of the advantage's sd (§12).

Limits: 4 episodes per substitution; train rules, sampled actions (the policy-driven axis carries its exploration noise, sd 0.07 of full scale against 0.32 for the mean); no game outcome.

## Correction of the mechanism of §12–13 and candidate link (2026-12-08, code reading + existing exports)

- **Wrong as first written**: « the shell is spawned after the fire decision's command has been applied ». `JoltPhysicEngine::step` runs the item producers (the shell spawn, `CanonItem::produce_jolt_items`, from the body's `GetWorldTransform()`) **before** `physics_system->Update`: the shell leaves along the gun body's true axis at the decision, before the new command moves anything. The substitution results of §13 stand (they are measurements); their mechanism was not what was written.
- What the code shows instead: `JoltItem::get_model_matrix()` extrapolates every active dynamic body by `engine.get_interpolation_delta()` = `local_time − wanted_frequency` along its linear and angular velocity. With the fixed step of training and probes (`delta` = `wanted_frequency`), `local_time` returns to 0 after each step ⟹ the delta is −1 frame: **every model matrix is the body one physics frame in the past**. The rendered vision, the panorama, `aim_geometry` (the `yaw` / `pitch` of every export, the oracle's servo and trigger) and the aim potential read model matrices; the shell reads the true body.
- Candidate link (b), not measured: for a gun with angular velocity $\omega$ the shell leaves $\omega \cdot \tfrac{1}{30}$ s ahead of the axis the agent sees and the exports log. A still gun (oracle: 0.06° per decision) is unaffected; the policy's gun moves a median 1.1–1.3° per decision (≈ 0.4°/frame on average, instantaneous velocity not exported). It would explain why the logged error barely predicts the hit (§12 A) and why the loss grows with distance.
- Evidence on existing exports, compatible, not decisive: the policy's missed well-aimed shells at 60–100 m are near misses that fly past the target (46 % land at least one decision later than the direct flight time, median distance to the target 6.7 m against 4.7 m for hits), while the oracle's misses are short ones (71 % land within one decision, median 50 m: terrain). Against: the hit does not fall with the error's change over the previous decision (0.58 / 0.60 / 0.60 / 0.62).
- Discriminating evaluator, not run (« diagnostic jetable, pas un remède »; build + launch ⟹ G7): a throw-away build whose `get_interpolation_delta()` returns 0 (observation, geometry and shell on the same pose), same checkpoint, probes `--oracle --oracle_policy_yaw`, `--oracle_policy_pitch` and the plain policy. Lag is the link ⟹ the hit at equal error rises to the oracle's (0.91 / 0.83 at 60–100 / 100–150 m) from 0.79 / 0.58 (yaw), 0.80 / 0.54 (pitch), 0.63 (policy). Not the link ⟹ unchanged.

## 14. The one-frame view lag, measured — and what it overturns in §12–13 (2026-12-08)

« Diagnostic jetable, pas un remède. » Launch authorised by the developer (G7): throw-away worktree at `2a399c9b` (inference code = the probe binary's, the two differing lines since `3f813b7e` are a curriculum line and a CMake target) with `JoltPhysicEngine::get_interpolation_delta()` returning 0, probe target only (build 16:19–16:21, nothing committed); probes `save_36_side500_nolag_policy` (8 ep.), `save_36_side500_nolag_oracle_policy_{yaw,pitch}` (4 ep. each), 16:21–16:32, GPU shared. With a zero delta `aim_geometry` (logged errors, oracle), the drawn bodies, the proprioception and the shell are on the same pose. Scripts `hit_like_for_like.py`, `aim_error_in_window.py`.

Rule written before: lag is the link ⟹ the hit at equal error rises to the oracle's (0.91 / 0.83 at 60–100 / 100–150 m); not the link ⟹ unchanged.

Hit/shell, both errors < 1° at the fire decision, fire path clear (n):

| who drives | view | 0–60 m | 60–100 m | 100–150 m | 150–250 m |
|---|---|---|---|---|---|
| oracle gun and trigger (§5) | one frame late | 0.934 | 0.906 | 0.826 | 0.608 |
| policy yaw, oracle pitch and trigger | one frame late (§13) | 0.958 | 0.791 | 0.584 | 0.488 |
| policy yaw, oracle pitch and trigger | **no lag** | 0.983 (352) | **0.944** (450) | **0.901** (203) | 0.783 (115) |
| policy pitch, oracle yaw and trigger | one frame late (§13) | 0.971 | 0.803 | 0.539 | 0.385 |
| policy pitch, oracle yaw and trigger | **no lag** | 0.963 (296) | **0.921** (502) | **0.812** (253) | 0.504 (226) |
| policy gun and trigger | one frame late (§12) | 0.848 | 0.627 | 0.573 (48) | – |
| policy gun and trigger | **no lag** | 0.923 (97) | **0.832** (187) | 0.545 (22) | – |

- **Rule met: the lag is the link.** With the view on the true pose, the policy's yaw or pitch under the oracle's trigger hits like the full oracle (0.94 / 0.90 and 0.92 / 0.81 against 0.79 / 0.58 and 0.80 / 0.54).
- **Overturned in §12–13**: « the aim error at the fire decision barely predicts the hit » and « each gun axis driven by the policy costs hits at equal aim error » were statements about the *logged* error, which is the gun one frame late: at equal logged error the true error was not equal for a moving gun. With the true error the hit follows it — no-lag policy export, combined error $\sqrt{\text{yaw}^2 + (\text{pitch}+\text{drop})^2}$ 0–1 / 1–2 / 2–3 / 3–5 / 5–10°: 0.90 / 0.82 / 0.79 / 0.65 / 0.38 at 0–60 m, 0.80 / 0.66 / 0.52 / 0.40 / 0.21 at 60–100 m, 0.50 / 0.32 / 0.23 / 0.19 at 100–150 m — and a moving gun fired at the truly aligned instant does not cost hits. What stands of §13: the policy's trigger on the oracle's still gun (0.874 / 0.728), the hit by command size as a description, every count.
- **The lag removed at inference does not change the policy's results**: hit/shell over all shots 0.701 / 0.527 / 0.269 (lag: 0.700 / 0.507 / 0.275), kill reward 13–20 per episode (14–21), hits 247–306 (265–317). The policy was trained under the lag and the fresher view perturbs it (decisions with the nearest within 5°: 0.204 against 0.283 at 60–100 m).
- **What limits its hits, read on true errors**: it fires with a combined true error of median 2.9° / 2.4° / 2.2° (0–60 / 60–100 / 100–150 m); 9–13 % of its shots are within 1°, 46–52 % beyond 2°. (No-lag export, slightly off the policy's distribution.)
- Size of the lag for this policy: the logged gun motion was 1.5–1.6° per decision (§10), the true one is 2.8–3.2° (no-lag export) ⟹ of the order of 1° per physics frame, the order of the target's half-width at 100 m (1.1–1.8°). Under the lag the instant the image shows the gun on the target is not the instant it is on it, unless the gun is still.
- Not measured, and not measurable at inference: what a policy trained without the lag would learn. Only a training decides (G4).
- Consequence for earlier sections: every `yaw` / `pitch` of this note before §14 is the gun one frame late — consistent with the image the agent sees (§8, §9, §11 read the image, they stand), not with where a shell goes when the gun moves (§4 « failed instrument », §12 A). The oracle's still gun is unaffected (§5–6 stand).

## Chain after §14 (replaces the chain after the substitutions)

a. structural, measured: `aim_geometry` — every exported aim error, the oracle's servo and trigger — and the aim potential read the gun one physics frame late, while the shell and the main vision's camera are on the true gun pose (scope below); for a gun in motion the logged error is off by its angular velocity × 1/30 s (≈ 1° at this policy's gun speed);
b. the policy's gun is always in motion near the target (true motion 2.8–3.2° per decision) and it fires with a true error of median 2.2–2.9°;
c. the hit follows the true error and the distance (0.80 → 0.40 from < 1° to 3–5° at 60–100 m; 0.50 → 0.19 at 100–150 m) ⟹ few far hits;
d. the trigger tracks the hit probability (§1) ⟹ few far shots, each losing shells (§2);
e. open: why the policy fires at a true error of 2–3°. The fine-aim readings made on the late geometry must be redone on the true one before they are used: the servo of §7 and the 1.5° head reading of §8 carry ≈ 1° of label noise.

## Scope of the lag (2026-12-08, code reading after §14) — the main vision is not late

- **Not late**: the main vision's camera. `JoltTank` builds it as `view::CollisionCamera(canon_item, …)` and `CanonItem::pos()` / `look()` / `up()` read the body's `GetWorldTransform()`: the optical axis of the 256 × 128 view is the true gun axis, the one the shell leaves along. A target at the centre of the image is truly on the axis. The statement « the agent sees its gun one frame late » made to the developer and in the first version of §14 is **wrong for the main view**.
- **Late by one physics frame under the fixed step** (readers of `get_model_matrix()`): the bodies drawn in the vision and the panorama (the agent's own barrel in its image; other tanks, ≤ 0.3 m at 10 m/s), the panorama camera (`PanoramaCamera::pos` / `look`), the part positions and axes of the proprioception (`JoltEnemyTank::get_proprioception`; velocities are true), `TrainTankEnvironment::aim_geometry` (every exported `yaw` / `pitch` / `best_*`, the oracle), `aim_potentials` (the shaping reward), the match's geometry (`probe/match.cpp`).
- Consequences: (1) the substitution loss of §13 was the **oracle's trigger** firing on a late axis, an instrument effect; nothing in §13–14 shows the lag costing the policy hits, and removing it at inference does not help it (§14). (2) The exported aim error is the true error plus ≈ 1° of noise for this policy's gun ⟹ the floor near 0.9° of every supervised reader (§11) is the label, not the readers; the head reading of §8 (1.5°) and the servo fit of §7 (R² 0.04–0.26) are lower bounds on what the policy really does with the true error. Seen in the data before it was understood: the main-view readout of the yaw regressed on the yaw at t − 1 / t gives −0.29 / +0.48 (the image is ahead of the label along the motion). (3) What stands untouched: hits and their counts, the oracle on its still gun (§5–6), the trigger (§1, §13), the resolution test (§11, both arms share the label noise), the true-error hit curve of §14.
- Still not known: the true error at which the policy fires in its trained regime (§14 measured it with the proprioception changed by the zero delta: nearest within 5° 0.204 against 0.283).
- Next instrument, not run: a throw-away build that keeps the model matrices late (the policy's inputs as trained) but logs the geometry on the true pose; then §7, §8 and the error at fire redone on true labels. Build + launch ⟹ G7.

## 15. Re-tests on corrected readings (2026-12-08, the developer's order)

Order (verbatim): « tu le corriges (proprioception/panorama/corps déssinés) pour les matchs et sondes et tu re-testes les hypothèses qui ont été réfuté avant. Puis si c'est concluant on le code sur l'entrainement ». Launch authorised (G7), 17:41–18:31, GPU shared. Two throw-away builds at `2a399c9b`, nothing committed:

- **A — everything corrected**: `get_interpolation_delta()` returns 0 (proprioception, panorama camera, drawn bodies, geometry, oracle, `aim_p`). Exports `save_36_side500_nolag_ep16_allframes` (16 ep., 267 584 decisions, frames + features, 26 GB), `save_36_side500_nolag_oracle_tol1` (4 ep.), matches `matches/save_36_nolag_side{500,1000}` (8 matches each, seeds 0–7).
- **B — control**: inputs late as trained, only `aim_geometry` / `wreck_sightings` on the true pose. Export `save_36_side500_truegeom_ep8_feat` (8 ep., 122 023 decisions, features). B is the reading of the checkpoint in its trained regime; A mixes true readings and shifted inputs.

« Conclusive », written before: a hypothesis refuted earlier changes verdict on the corrected readings, or the game match on build A moves a game outcome beyond the match-to-match sd.

| re-test | before (late readings) | corrected | verdict |
|---|---|---|---|
| the command follows the fine error (`servo_near_target.py`, B; known answer oracle 0.30 / 1.00) | yaw gain 1.33–1.43, R² 0.17, sign flips 0.36–0.43 (60–100 m: 1.33 / 0.17 / 0.36) | yaw gain 1.77–1.88, R² 0.50–0.52, flips 0.59–0.61 under 100 m; 1.54 / 0.49 / 0.57 at 100–150 m; pitch gain 1.15–1.29, R² 0.46–0.55, flips 0.53–0.62 | **overturned**: the command follows the true error and over-corrects |
| the aim error at the shot predicts the hit (`fine_correction_credit.py` A, B) | flat (60–100 m: 0.54 / 0.57 / 0.51 / 0.53 / 0.46) | 0.61 / 0.58 / 0.62 / 0.50 / 0.39 / 0.23 at \|yaw\| 0–0.5 / 0.5–1 / 1–2 / 2–3 / 3–5 / 5–10° (B, 60–100 m) | **overturned** (§14) |
| the head reads the fine error (`fine_error_readout.py`, B; rule ≤ 0.6° control, ≥ 1.2° perception) | yaw 1.48° (R² 0.45) / 1.58° (0.46) at 60–100 / 100–150 m | 1.30° (0.68) / 1.69° (0.54); CNN output 1.04° (0.80) / 1.39° (0.69); corr(μ, decoded) −0.86 | unchanged side (perception), R² up; the CNN output now reads better than the head inputs |
| the encoder as built can read it, and resolution (`fine_error_supervised.py`, A frames, ≈ 46 000 training frames, 60–150 m) | same architecture 0.88° (0.82), half resolution 0.93°; crop 0.95° / 0.95° | 0.65° (0.93), half 0.77° (× 1.18); crop 0.80° / 0.79° (× 0.99); pitch × 0.95 / × 1.00 | floor down as predicted (the late label), 0.6° not reached; resolution: three comparisons of four within 10 %, the actor's architecture on yaw between the thresholds — not a lever by the rule, weaker than before |
| nearest-enemy potential (`nearest_potential_far.py`, B) | shaping 1.5 % of the advantage's sd; hold on an aligned non-nearest target = nearest (0.58 vs 0.60 at 100–150 m); goes to the nearest 0.04 | 1.5 %; hold 0.438 (n 709) vs 0.649 (n 230) at 100–150 m, 0.434 vs 0.476 at 60–100 m; goes to the nearest 0.06–0.07; trigger 0.41 vs 0.62 | not retained (weight, and the gun does not go to the nearest); one indicator moved: non-nearest far targets are held less |
| credit of a fine correction (`fine_correction_credit.py`, B and A) | return −0.05…−0.13 sd per degree; noise credit within ± 2 se of 0 | return −0.12 / −0.13 sd per degree at 60–100 / 100–150 m (B); noise credit within ± 2 se of 0 (se 0.011–0.028) | unchanged: neither shown absent nor present |
| hit at equal true error, clear path (`hit_like_for_like.py`) | – | policy (B) 0.900 / 0.787 / 0.514 (n 36) vs oracle (A) 0.971 / 0.871 / 0.827 at 0–60 / 60–100 / 100–150 m | at equal true error the policy is close to the oracle under 100 m; 100–150 m undecided (n 36) |

Game match, build A against the reference match of save_36 (late build), 8 matches per side, mean ± sd: nothing beyond the sds. Worse first: living tanks dry at 60 s 0.70 ± 0.12 vs 0.60 ± 0.10 (side 500). Hit/shell 0.34 ± 0.03 vs 0.33 ± 0.03 (side 500), 0.13 ± 0.08 vs 0.14 ± 0.05 (side 1000); kills/tank 0.46 ± 0.09 vs 0.42 ± 0.08 and 0.09 vs 0.07; armed within 5° of a target 0.29 vs 0.25 and 0.28 vs 0.29; armed gun < −5° 0.11 vs 0.12.

True state of the checkpoint in its trained regime (B, `aim_error_in_window.py`): nearest within 5° on 0.343 / 0.290 / 0.190 of decisions (0–60 / 60–100 / 100–150 m), median \|yaw\| 1.90° / 1.76° / 1.98°, both errors within 1° on 0.09 / 0.13 / 0.09, true gun motion 2.5–2.9° per decision.

Reading:

- By the rule: **conclusive for the readings** (two verdicts overturned), **not for the game** (no outcome beyond the sds; a checkpoint trained under the lag gains nothing from its removal at inference).
- New lead from the overturned verdict, not an established cause: near the target the policy's mean command asks 1.8 × the yaw error and 1.2 × the elevation error per decision (the oracle is stable at 0.3 with the hinges' response), the error changes sign on 0.6 of consecutive decisions, the gun swings 2.5–2.9° per decision around the target and the shot leaves at a median 2° — an over-correcting servo. Competing with it: the exploration noise (median σ 0.048 of 18° per decision = 0.9° per decision under sampled actions) and the head reading (1.3–1.7°).
- Discriminating evaluator, not run (« diagnostic jetable, pas un remède », launch ⟹ G7): the same checkpoint with deterministic actions (removes the noise), and with the gun command scaled down near the target at inference (removes the gain) — which one settles the gun and raises the hit at 100–150 m.

## 16. Why the gun swings around the target: noise, gain or reading (2026-12-08)

« Diagnostic jetable, pas un remède. » Launch authorised by the developer (G7), 18:42–19:03, GPU shared. Throw-away build B of §15 (inputs late as trained, geometry on the true pose) plus an environment variable `ARENAI_DIAG_GAIN` in its probe: the sampled turret and canon commands are multiplied by it when the best-aligned living enemy is within 5° of the gun axis. Probes, 8 ep., side 500: `save_36_side500_truegeom_det` (`--deterministic`), `_gain025` (gain 0.25), `_det_gain025` (both); reference `_ep8_feat` (§15). Scripts `servo_near_target.py`, `aim_error_in_window.py`, `hit_like_for_like.py`.

Rule written before: the gun « settles » = the yaw error changes sign on < 0.3 of consecutive decisions **and** its median falls under 1°. Settles when deterministic ⟹ exploration noise; settles with the command divided ⟹ gain; in neither ⟹ the reading of the error.

| 60–100 / 100–150 m | sampled, gain 1 (reference) | deterministic | gain ÷ 4 | deterministic + gain ÷ 4 |
|---|---|---|---|---|
| yaw error sign flips (armed, in the window) | 0.59 / 0.57 | 0.56 / 0.45 | 0.10 / 0.10 | 0.09 / 0.05 |
| gun yaw motion per decision, median | 2.45° / 2.93° | 1.98° / 2.38° | 0.34° / 0.45° | 0.21° / 0.28° |
| median \|yaw\| in the window | 1.76° / 1.98° | 1.62° / 1.86° | 1.60° / 2.07° | 1.49° / 1.93° |
| median \|pitch\| in the window | 1.29° / 1.54° | 1.26° / 1.55° | 0.83° / 0.95° | 1.02° / 0.94° |
| both errors within 1° (share of the window) | 0.127 / 0.085 | 0.152 / 0.100 | 0.190 / 0.127 | 0.199 / 0.142 |
| hit/shell, all shots on the nearest | 0.522 / 0.331 | 0.578 / 0.339 | 0.617 / 0.298 | 0.664 / 0.346 |
| hit/shell, clear path | 0.571 / 0.373 | 0.599 / 0.432 | 0.712 / 0.289 | 0.766 / 0.451 |

Under 60 m, hit/shell over all shots: 0.744 / 0.762 / 0.698 / 0.799.

- **Exploration noise: not the cause.** Deterministic actions leave the swing (flips 0.56, motion 2.0°) and the error (1.62°).
- **Gain: the cause of the swing, not of the error.** With the command divided by 4 the gun stops (flips 0.10, motion 0.3° per decision), the elevation error falls (1.29° → 0.83°, 1.54° → 0.95°) and the hit rises under 100 m (0.52 → 0.62–0.66 at 60–100 m). The yaw error does not move (1.5–2.1°), nor the hit at 100–150 m (0.30–0.35).
- **What is left once both are removed: no static correction of a small yaw error.** In `_det_gain025` the gun is still (autocorrelation of the yaw error +0.95 / +0.86 / +0.73 at 1 / 5 / 20 decisions) and rests beside the target: signed yaw median +1.13°, quartiles −0.43° / +2.43°, per-tank-episode means spread by 1.43°. There the policy's mean yaw command is ≈ 0 whatever the error — tanh(μ) +0.017 / +0.022 / +0.012 / +0.008 / −0.005 / −0.019 for an error in [−4, −2) / [−2, −1) / [−1, 0) / [0, 1) / [1, 2) / [2, 4)° — against +0.327 / +0.183 / +0.090 / +0.010 / −0.073 / −0.190 in the reference, whose zero crossing already sits near +0.6…+1°. By the rule: third branch for the yaw (the reading), with the gain as the cause of the swing.
- Limits: the divided command is off the policy's distribution (its commands no longer move the gun as trained), so « no static correction » is established for that regime only; in the trained regime the supports are the +0.6° offset of the zero crossing and the head reading at 1.3–1.7° (§15). 8 episodes per condition, train rules.

## Chain after §16 (replaces the earlier chains)

a. near the target the mean gun command over-corrects (yaw 1.8 ×, elevation 1.2 × the error per decision; stable oracle 0.3) ⟹ the gun swings 2.5–2.9° per decision — **measured, causal for the swing by intervention** (÷ 4 stops it); it costs ≈ 0.10–0.14 of hit/shell under 100 m;
b. under the swing, the policy does not place the gun finer than ≈ 1.5–2° in yaw: with the gun still it issues no correction for a yaw error inside ± 4° — **measured off-distribution, lead in the trained regime**; elevation is placed to ≈ 0.8–1.0°;
c. the hit follows the true error and the distance (§14–15) ⟹ at 100–150 m, where the target is 1.1–1.8° wide on each side, the yaw placement caps the hit near 0.3 whatever the swing;
d. the trigger tracks the hit probability (§1) ⟹ few far shots, each losing shells (§2);
e. open: why no fine yaw correction (reading of the image at the head, 1.3–1.7°, against 0.65° for a supervised reader on the same architecture; credit of fine corrections not distinguishable from zero).

## 17. Why no finer yaw placement — free readings (2026-12-08, existing exports, ad hoc)

Shots of the four true-error exports pooled (`truegeom_ep8_feat`, `truegeom_det`, `nolag_ep16_allframes`, `nolag_policy`), hit/shell by true error on one axis at the shot, the other axis under 1° (n 77–589 per cell):

| error at the shot | 0–0.5° | 0.5–1° | 1–1.5° | 1.5–2° | 2–3° | 3–5° |
|---|---|---|---|---|---|---|
| yaw, target at 0–60 m | 0.87 | 0.86 | 0.87 | 0.87 | 0.83 | 0.82 |
| yaw, 60–100 m | 0.75 | 0.72 | 0.73 | 0.75 | 0.66 | 0.46 |
| yaw, 100–150 m | 0.61 | 0.56 | 0.58 | 0.49 | 0.34 | 0.12 |
| pitch + drop, 0–60 m | 0.85 | 0.88 | 0.83 | 0.76 | 0.66 | 0.43 |
| pitch + drop, 60–100 m | 0.75 | 0.72 | 0.64 | 0.59 | 0.32 | 0.24 |
| pitch + drop, 100–150 m | 0.57 | 0.62 | 0.36 | 0.13 | 0.20 | 0.17 |

- **The policy places each axis at the tolerance of the targets under 100 m**: a yaw error costs nothing up to 2° at 60–100 m (5° under 60 m) and the gun is placed at 1.5–2.0° in yaw; an elevation error costs from 1° and the gun is placed at 0.8–1.0° (§16, gun still). At 100–150 m the yaw tolerance shrinks to ≈ 1.5° and the same 1.5–2° placement costs 0.1–0.3 of hit.
- Distances trained on: spaced spawn, nearest neighbour ≥ $0.6\,\text{side}/\sqrt{32}$; bins 0–3 (sides 250–794, i.e. 27–84 m) were the only ones open until 1371 k (analysis.md), save_36 is at 985 k ⟹ **candidate cause**: under 100 m the event reward is flat inside ± 2° of yaw, so nothing in the learning signal asks for a finer yaw; the distances that would ask for it were not yet delivered by the curriculum. Not an established cause: one checkpoint.
- The static correction exists in the trained regime, weaker: slope of tanh(μ) on the yaw error −0.051 per degree (nominal gain 0.9, R² 0.20) when the gun moved < 0.3° over the previous decision, −0.116 (gain 2.1, R² 0.58) when it moved > 4° (control export B) ⟹ the « mean command ≈ 0 » of §16 is partly the off-distribution regime of the divided command. Gun still (§16 export): 140 stays ≥ 30 decisions, median \|yaw\| 2.18° at entry, 1.56° after 5 decisions, 1.50° after 15, 1.77° after 30; rest side = entry side on 0.56–0.58 (no pure dead-zone stop).
- Discriminating evaluator, not run (launch ⟹ G7): the same true-geometry probe on save_56 (1513 k) and save_72 (1944 k), after bin 4 (sides 790–1050, 84–111 m) opened at 1371 k. Candidate holds ⟹ the yaw placement tightens (median \|yaw\| in the window under the 1.76° / 1.98° of save_36 at 60–100 / 100–150 m) and the hit at 100–150 m rises; unchanged at save_72 ⟹ the candidate is not enough (reading or credit). Already compatible: game match s56 vs s36, side 1000, hit/shell 0.21 vs 0.14.

## 18. Does the yaw placement tighten once the far sides are trained? save_56 and save_72 on true geometry — no (2026-12-08)

Launch authorised by the developer (G7), 19:18–19:34, GPU shared. Throw-away build B (inputs as trained, geometry on the true pose), probes `save_56_side500_truegeom` (1513 k) and `save_72_side500_truegeom` (1944 k), 8 ep., side 500, sampled actions; reference `save_36_side500_truegeom_ep8_feat` (985 k). Bin 4 (sides 790–1050) opened at 1371 k.

Rule written before (§17): the candidate « not yet trained at the distances that ask for a finer yaw » holds ⟹ the median \|yaw\| in the window falls under save_36's 1.76° / 1.98° (60–100 / 100–150 m) and the hit at 100–150 m rises; unchanged at save_72 ⟹ the candidate is not enough.

| 60–100 / 100–150 m | save_36 (985 k) | save_56 (1513 k) | save_72 (1944 k) |
|---|---|---|---|
| median \|yaw\| in the window | 1.76° / 1.98° | 2.04° / 1.96° | 2.06° / 2.10° |
| median \|pitch\| in the window | 1.29° / 1.54° | 1.39° / 1.43° | 1.77° / 1.77° |
| both errors within 1° | 0.127 / 0.085 | 0.098 / 0.097 | 0.075 / 0.078 |
| gun yaw motion per decision, median | 2.45° / 2.93° | 3.99° / 3.64° | 4.18° / 4.02° |
| yaw gain / sign flips (armed) | 1.77 / 0.59, 1.54 / 0.57 | 2.14 / 0.68, 1.41 / 0.53 | 1.98 / 0.66, 1.38 / 0.56 |
| hit/shell, all shots on the nearest | 0.522 / 0.331 | 0.475 / 0.413 | 0.559 / 0.367 |
| hit/shell, clear path | 0.571 / 0.373 | 0.511 / 0.459 | 0.622 / 0.442 |

Whole window 60–150 m: sd of tanh(μ) 0.291 → 0.361 → 0.377 (yaw), 0.468 → 0.420 → 0.656 (elevation); median σ 0.044 → 0.064 → 0.019 (yaw; 0.78° → 1.14° → 0.33° per decision), 0.085 → 0.098 → 0.029 (elevation); slope of tanh(μ) per degree of error −0.085 → −0.111 → −0.108 (yaw), −0.170 → −0.152 → −0.212 (elevation); elevation motion 2.18° → 1.77° → 3.41° per decision. Per episode (train rules): kill reward 15.6 → 16.3 → 24.1, hits 295 → 287 → 406, hit per shell fired 0.38 → 0.36 → 0.46.

- **Rule: the candidate is not enough.** 570 k and 960 k of index later, far sides open, the yaw placement has not tightened (2.0–2.1°) and the elevation one has loosened (1.77°). The hit at 100–150 m gains 0.04–0.08 (se ≈ 0.03), without any finer placement.
- **The swing grows with training**: gun yaw motion 2.5° → 4.0° → 4.2° per decision, mean commands wider (sd of tanh(μ) up on both axes), while the exploration noise has fallen to 0.3° per decision at save_72 ⟹ the over-correction is the learned mean behaviour, strengthening, not noise and not a transient.
- Still the run's train-rule indicators rise (hits and kills per episode at save_72): the policy scores more while aiming no finer.
- Lead, not established: the event reward under 100 m tolerates ± 2° of yaw (§17) and counts hits, so a gun that sweeps through the target and fires on the pass is paid like a still one, and nothing in the signal opposes the sweep; at 100–150 m the same behaviour caps the hit.

## 19. What the reward pays near the target — sweep-and-fire as a local optimum (2026-12-08, existing exports, ad hoc)

True-geometry exports `save_36_side500_truegeom_ep8_feat` and `save_72_side500_truegeom` with their `_rewards.csv` and `_shots.csv`; event λ-return E (λ 0.95, in units of σ_R), combined true error $\sqrt{\text{yaw}^2 + (\text{pitch}+\text{drop})^2}$, gun motion = change of that error vector over the previous decision.

| measured | save_36 | save_72 |
|---|---|---|
| hit/shell at true error < 2°, by gun motion 1–3 / 3–6 / > 6° per decision, 60–100 m | 0.68 / 0.67 / 0.64 | 0.52 (n 25) / 0.73 / 0.75 |
| hit/shell by true error 0–1 / 1–2 / 2–3 / 3–5°, 60–100 m | 0.71 / 0.65 / 0.54 / 0.36 | 0.78 / 0.71 / 0.56 / 0.32 |
| same, 100–150 m | 0.43 / 0.43 / 0.42 / 0.20 | 0.67 / 0.42 / 0.25 / 0.22 |
| trigger probability by true error 0–1 / 1–2 / 2–3 / 3–5 / 5–10°, 60–100 m | 0.86 / 0.77 / 0.62 / 0.44 / 0.20 | 0.77 / 0.67 / 0.50 / 0.21 / 0.05 |
| same, 100–150 m | 0.75 / 0.60 / 0.47 / 0.19 / 0.07 | 0.68 / 0.48 / 0.31 / 0.10 / 0.02 |
| share of the shots fired at true error 0–1 / 1–2 / 2–3 / 3–5°, 60–100 m | 0.14 / 0.28 / 0.24 / 0.22 | 0.15 / 0.30 / 0.25 / 0.20 |
| armed decisions with a true error < 1° (share of the armed decisions of the band, both bands) | 0.01 | 0.01 |
| armed decisions near the target with the gun moving < 1° per decision | 2–4 % (12–26 per cell) | ≈ 0 (0–6 per cell) |
| E at error 1–2°, gun motion 1–3 / 3–6 / > 6°, 60–100 m | +0.49 / +0.43 / +0.35 | +0.26 (n 41) / +0.37 / +0.37 |
| E at error 0–1° and 1–2°, gun motion 3–6 / > 6°, 100–150 m | – | +0.32 / +0.14 and +0.22 / +0.12 |

- **A moving gun costs nothing per shot**: at equal true error the hit does not depend on the gun's motion (the shell leaves along the true axis of the decision).
- **Under 100 m a shot on the pass pays**: fired at 1–3° of true error it hits 0.54–0.71, above the 0.5 that returns its shell (2 shells per hit); placing under 1° would add ≈ 0.06 per shot. The trigger follows the true error (0.86 → 0.20) and takes the passes.
- **The still gun is never visited**: 2–4 % of armed decisions near the target at save_36, none at save_72, while σ falls (0.044 → 0.019, §18) ⟹ the signal has almost no sample of what a settled gun earns; where the gun is slower the return is higher (save_36 60–100 m, save_72 100–150 m), the sign of a gradient the policy does not climb.
- **The global optimum is far**: the same trigger on a still, well-laid gun (§13, `oracle_policy_fire`) earns a kill reward of 32–45 per episode against 14–21, and hits 0.54 against 0.33 at 100–150 m.
- Reading, candidate cause with every link but the last measured: under 100 m the event reward is nearly flat in aim error inside ± 2–3° and indifferent to gun motion, so « sweep through the target and fire on the pass » is a stable way to earn it; the policy settles there, its exploration shrinks, and the settled-gun behaviour that pays twice as much is never sampled. At 100–150 m a pass leaves the gun within 1° on 1 % of armed decisions ⟹ few far hits. Not measured: that the policy could leave this optimum under another signal — only a training can say (G4).

## 20. Two leads put to the developer, and the offline evaluator of the second (2026-12-08, ad hoc, no launch)

Leads against the candidate cause of §19, none validated (formulation / gameplay ⟹ G3 / G2, effect on learning ⟹ G4):

- **L1 — non-linear gun command** $u = u_{max}\,\mathrm{sign}(a)\,|a|^p$ ($a$ the tanh-Gaussian action, $u$ the rate, $p$ = 3) in place of $u = u_{max}\,a$. Targets « the still gun is never sampled »: with the linear map the sampling noise alone moves the gun $\sigma \cdot 18°$ = 0.8–1.1° per decision at save_36 / save_56; with the cubic map the noise around a zero command vanishes ($\partial u/\partial a = 0$ at 0) and the fine rates occupy a large part of the action range (0.3° per decision ⟷ $a$ = 0.26). Still a velocity command (the refused lever of 2026-09-24 is the absolute position command and the stiffer motor); not the coloured noise / σ cap removed on 2026-11-21. The player's gamepad has a dead zone only (`gamepad.cpp`). Evaluator defined, not run: oracle gun with the policy's σ injected on its command, linear vs cubic map.
- **L2 — shot dispersion growing with the gun's angular speed** (game mechanic, the player's tank included). Targets « a moving gun costs nothing per shot ». Not a reward term (the refused family of 2026-11-07 / 11-09 is a fire or miss cost in the reward).

Offline evaluator of L2 (hit table by band × combined true error from the pooled true-geometry shots of s36 / s56 / s72; each shot's error perturbed by a normal deviation of sd κ × the gun's motion over the previous decision, per axis; κ 0 reproduces the measured hit: 0.733 / 0.541 / 0.329 against 0.744 / 0.524 / 0.332):

| expected hit/shell | κ 0 (today) | κ 0.33 | κ 0.67 | κ 1 |
|---|---|---|---|---|
| s36, 60–100 m | 0.541 | 0.507 | 0.444 | 0.395 |
| s36, 100–150 m | 0.329 | 0.296 | 0.241 | 0.202 |
| s72, 60–100 m | 0.558 | 0.499 | 0.406 | 0.346 |
| s72, 100–150 m | 0.370 | 0.322 | 0.242 | 0.189 |

A gun still at the same errors keeps the κ 0 column. Median gun motion at the shot: 3.5° (yaw) / 2.2° (pitch) per decision at s36, 5.1° / 3.3° at s72. ⟹ from κ ≈ 0.5 the sweep-and-fire shot falls under the 0.5 that returns its shell at 60–100 m: the mechanic would open a gap of 0.10–0.20 of hit per shot between a settled and a sweeping gun. Size of an incentive, not evidence of learning.

## 21. Evaluator of lead L1: exploration noise on the oracle's gun, linear vs cubic command (2026-12-08)

« Diagnostic jetable, pas un remède. » Launch authorised by the developer (G7), 19:51–19:57, GPU shared. Throw-away build B plus `ARENAI_DIAG_NOISE` (σ) and `ARENAI_DIAG_EXPO` ($p$) in its probe: on the oracle's turret and canon commands $u \in [-1, 1]$, $a = \mathrm{sign}(u)|u|^{1/p} + \sigma\varepsilon$, $\varepsilon \sim \mathcal N(0, 1)$, command applied $\mathrm{sign}(a)|a|^p$; $p$ = 1 is today's linear map. Probes `save_36_side500_truegeom_oracle_noise{0, 0.05_expo1, 0.05_expo3, 0.1_expo1, 0.1_expo3}`, 4 ep., side 500, `--oracle --oracle_tolerance 1` (the oracle's trigger fires only with both true errors under 1°).

Prediction written before: linear map ⟹ the noise alone moves the gun ≈ 0.9° per decision at σ 0.05 and the hit at 100–150 m falls under the oracle's; cubic ⟹ as the oracle.

| 60–100 / 100–150 m | no noise | σ 0.05 linear | σ 0.05 cubic | σ 0.10 linear | σ 0.10 cubic |
|---|---|---|---|---|---|
| median \|yaw\| in the window | 0.51° / 0.23° | 1.04° / 0.98° | 0.34° / 0.26° | 1.64° / 1.61° | 0.25° / 0.21° |
| both errors within 1° (share of the window) | 0.67 / 0.82 | 0.40 / 0.39 | 0.76 / 0.83 | 0.19 / 0.20 | 0.81 / 0.80 |
| gun yaw motion per decision, median | 0.10° / 0.06° | 0.60° / 0.59° | 0.11° / 0.08° | 1.13° / 1.11° | 0.13° / 0.12° |
| hit/shell, clear path | 0.898 / 0.815 | 0.933 / 0.816 | 0.908 / 0.703 | 0.944 / 0.901 | 0.901 / 0.740 |
| kill reward per episode | 32.8 | 28.8 | 33.8 | 26.5 | 36.0 |

- **Met on the gun, not on the hit per shell.** Under the linear command the sampling noise alone keeps a perfectly commanded gun 1.0° (σ 0.05) to 1.6° (σ 0.10) off the target and within 1° on 0.39 / 0.19 of the decisions instead of 0.67–0.82 — at σ 0.10 the level measured on the policy (1.8–2.0°, 0.09–0.13). Under the cubic command the same noise leaves the gun as without noise (0.2–0.3°, 0.76–0.83). The hit per shell does not fall because the oracle's trigger waits for the alignment; the cost shows in the time on target and in the kills (−12 % / −19 % linear, none cubic). The prediction as worded on the hit was wrong.
- What it establishes: with today's rate command, exploring ($\sigma$ 0.044–0.064 at save_36–56, more earlier) and holding the gun within 1° are incompatible — a settled gun cannot be sampled while the policy explores, whatever its mean. What it does not: that a policy trained with the cubic command settles (save_72 keeps its swing at σ 0.019: the over-gain is in the mean) — only a training says (G4).
