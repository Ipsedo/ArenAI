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

