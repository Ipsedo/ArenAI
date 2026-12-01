# 562 — origin of the turret sweep: five measurements (2026-12-01)

Run 562 (`48b3ac5f`), train rules, 32 tanks, 4 episodes, stochastic, GPU shared with the running training. All launches
authorised by the developer (G7). Binary = run code for measurements 1-3 (built 00:41); measurement 4 uses the same sources
plus the probe-only option `--swap_panorama`. Scripts: `.claude/skills/rl-hypothesis/scripts/{first_life,turret_credit,aim_potential_readings}.py`.
Decision rules written before the launches (chat, 2026-12-01).

## 1. Birth of the sweep — probes s1, s2, s3, s4, s6, s9 (side 550), with s0, s12, s15

| save | index, D | one direction | tanh of median \|μ canon_x\| | trigger ratio (p_al / p_off) | nearest < 60 m: gun within 5° / > 90° off | μ toward it at 5-30° | ρ(z along sweep, A) |
|---|---|---|---|---|---|---|---|
| s0 | 0, 250 | 0.56 | 0.00 | 1.0 (0.50 / 0.50) | 0.03 / 0.49 | 0.53 | −0.003 |
| s1 | 26 k, 250 | 0.71 | 0.12 | 1.1 (0.62 / 0.55) | 0.10 / 0.44 | 0.64 | +0.009 |
| s2 | 53 k, 300 | 0.73 | 0.13 | 1.2 (0.73 / 0.61) | 0.14 / 0.42 | 0.63 | +0.000 |
| s3 | 80 k, 350 | 0.78 | 0.26 | 1.3 (0.73 / 0.54) | 0.12 / 0.42 | 0.62 | +0.004 |
| s4 | 107 k, 350 | 0.78 | 0.25 | 1.5 (0.73 / 0.49) | 0.13 / 0.41 | 0.59 | −0.006 |
| s6 | 161 k, 450 | 0.81 | 0.33 | 2.0 (0.82 / 0.40) | 0.12 / 0.43 | 0.61 | +0.004 |
| s9 | 242 k, 600 | 0.92 | 0.54 | 6.4 (0.80 / 0.13) | 0.14 / 0.40 | 0.61 | −0.003 |
| s12 | 323 k, 750 | 0.91 | 0.72 | 15.6 (0.89 / 0.06) | 0.17 / 0.37 | 0.66 | ≈ 0 |
| s15 | 405 k, 900 | 0.89 | 0.67 | 14.8 (0.80 / 0.05) | 0.19 / 0.38 | 0.64 | −0.005 |

ρ = correlation of the canon_x action noise z = (atanh a − μ)/σ, signed along the sweep, with the critic-free λ-return
(events; identical with the shaping added); noise floor ≈ 0.005 (n 40-60 k armed decisions).

- The sweep has no birth date: its speed grows continuously from s1, with the curriculum bound D (0.12 at D 250-300 → 0.26 at
  D 350 → 0.33 at D 450 → 0.54 at D 600 → 0.72 at D 750).
- The short-range brake exists at s1 (26 k) and plateaus: gun within 5° of a < 60 m enemy 0.10 → 0.19 in 380 k index; gun
  > 90° off it 0.44 → 0.38; μ toward it at 5-30° 0.59-0.66 throughout.
- The rotation precedes the trigger selectivity (ratio 1.1-1.5 until s4, 6.4 at s9): « the trigger sorts first, then the sweep
  feeds it » is refuted on the order.
- ρ along the sweep is within noise at every save. Rule outcome: undecided — the instrument cannot see a push under ρ ≈ 0.005-0.01,
  and a speed growing ×6 over 300 k index needs no more; « drift, not the reward » is not established.

## 2. Turret oracle with the agent's trigger — s15, side 1000 (`--oracle --oracle_policy_fire`)

The oracle servoes yaw and elevation on the nearest enemy within its field (any line of sight); with no enemy in the field the
policy's command stays.

| | s15 as is | oracle 45° | oracle 360° |
|---|---|---|---|
| hit events per tank-second, first life | 0.127 | 0.182 (×1.4) | **0.346 (×2.7)** |
| reward per tank-second, first life | 0.029 | 0.042 | **0.097** |
| hits per tank-second, all lives | 0.130 | 0.153 (×1.2) | **0.267 (×2.1)** |
| hit/shell | 0.224 | 0.259 | **0.371** |
| nearest < 60 m: gun within 5° / > 90° off | 0.20 / 0.36 | 0.18 / 0.54 | **0.78 / 0.04** |

- Rule (≥ ×2 ⟹ local optimum; < ×1.2 ⟹ the reward does not pay aiming): **×2.1-2.7 ⟹ the event reward pays aiming, with the
  agent's own trigger; the sweep is a local optimum, not the optimum of the reward.**
- A perfect lock on what enters the main field (45°) yields ×1.2-1.4 only: what the reward pays is turning to the nearest enemy
  wherever it is — the panorama's information — not a better brake.

## 3. Sweep removed — s15, side 1000 (`--detrend_canon_x_steps 30`, disposable diagnostic, not a remedy)

| | s15 as is | sweep removed |
|---|---|---|
| hit events per tank-second, first life | 0.127 | 0.025 (÷5) |
| hits per tank-second, all lives | 0.130 | 0.019 (÷6.7) |
| hit/shell | 0.224 | 0.075 |
| nearest < 60 m: gun within 5° | 0.20 | 0.05 |

- Rule (hits fall ⟹ the sweep makes the alignments; unchanged ⟹ useless habit): **÷5-7 ⟹ the sweep makes the alignments;** any
  reduction of it without a tracking skill is punished by the event reward.

## 4. Panoramas swapped between tanks — s15, side 1000 (`--swap_panorama`, disposable diagnostic, not a remedy)

Each tank's networks read the panorama of the previous tank (natural statistics, wrong bearings). Probe target rebuilt
(16 s), probe 4 min 03 s.

| | s15 as is | panoramas swapped |
|---|---|---|
| turret in one direction / median \|μ canon_x\| | 0.905 / 0.82 | 0.922 / 0.82 |
| nearest < 60 m: gun within 5° / > 90° off | 0.198 / 0.361 | 0.205 / 0.367 |
| nearest 60-100 m: gun within 5° | 0.109 | 0.091 |
| trigger p_al / p_off | 0.769 / 0.044 | 0.802 / 0.042 |
| canon σ x / y | 0.374 / 0.194 | 0.380 / 0.201 |
| hit events per tank-second, first life | 0.127 | 0.116 (−9 %) |
| hits per tank-second, all lives; hit/shell | 0.126; 0.217 | 0.103 (−19 %); 0.197 |
| critic value, mean / sd | −0.127 / 0.373 | −0.147 / 0.307 |

- Rule (nothing changes ⟹ panorama not read; aim or hits fall ⟹ read, sweep chosen anyway): **the turret command and the time
  on target do not change ⟹ the actor's turret does not use the bearings of the panorama.** Hits −9 to −19 % and hit/shell −2
  points sit at the noise floor of one probe (hit/shell ±1 point, emptied reserve ×2): undecided, small at most.
- The swap does reach the networks: the critic's value distribution moves (sd 0.37 → 0.31) at unchanged behaviour.

## 5. What the actor's panorama encoding carries — s15 and s0, side 1000 (`--panorama_features`, `--features`)

Probe export of the actor's panorama encoder output (256 values, read through the module registry, no network surface
touched) and of the head inputs (liquid cell output, 128) plus the main-view encoding (256). Linear decoder,
cross-validated by tank-episode, 6 000 rows per class (`panorama_bearing_decoding.py`); AUC, chance 0.50 (shuffled labels
0.49-0.51). Labels on the nearest living enemy, yaw in the gun frame (the panorama's frame), line of sight not checked.
Rule written beforehand: panorama encoding ≈ s0 or ≈ 0.50 ⟹ the loss is in the encoder; encoding above s0 and head inputs
≈ 0.50 ⟹ lost in the cell; both above ⟹ carried to the heads and unused (credit).

| target | panorama encoding s15 | same, s0 (untrained) | head inputs s15 | main-view encoding s15 |
|---|---|---|---|---|
| gun world heading north / south (known answer: sky, relief) | **0.951** | 0.926 | 0.912 | 0.591 |
| gun world heading east / west | **0.951** | — | 0.920 | 0.564 |
| nearest enemy < 60 m vs > 200 m, any bearing | 0.503 | 0.493 | 0.712 | 0.647 |
| side (left / right, 30-150° off), nearest < 60 m | 0.499 | 0.521 | 0.567 | 0.510 |
| side, 60-100 m / 100-200 m / 200-400 m | 0.473 / 0.503 / 0.486 | 0.513 / 0.522 / — | 0.508 / 0.527 / 0.493 | 0.524 / 0.485 / 0.487 |
| rear (> 120°) vs front (< 60°), nearest < 60 m | 0.501 | 0.520 | 0.789 | 0.754 |

- Instrument valid: the same decoder reads the gun heading from the panorama encoding at 0.95; the encoding is alive
  (per-feature sd median 0.29, no dead feature, top 10 components 57 % of the variance).
- **Rule outcome: the loss is in the encoder.** At 405 k the actor's panorama encoder carries the landscape and nothing about
  the enemies — neither their side, nor their presence at short range — exactly like the untrained one (0.47-0.50 vs 0.49-0.52).
  Third occurrence after runs 554 / 555 (policy gradient alone, 512×32): the 1024×64, 4-block, learned-fold design of
  2026-11-30 does not change it.
- What the heads know of the enemy (presence 0.71, rear 0.79) is at the level of the main-view encoding (0.65, 0.75): it comes
  from the main view; the front / rear task is contaminated by enemies visible in the main field.
- Limits: linear decoder; one seed; nearest enemy only; the cell may guess the side of an enemy that just left the field of a
  one-directional sweep (head inputs, side < 60 m 0.57).

## 6. Credit side: saturation and credit horizon — offline replays on existing exports (free readings)

`potential_horizon_replay.py <probe prefix> <save folder>`; z = canon_x action noise signed toward the nearest enemy; credit =
critic-free $\sum_l (\gamma\lambda)^l (\gamma P_{l+1} - P_l)$ of the potential term alone; nearest enemy < 100 m; cell noise floor
0.009-0.015. `p_near` = knee potential of the nearest living enemy only (line of sight not checked; on the axis it averages
0.287 vs 0.283 for the code).

| gun offset to the nearest | nearest-enemy potential, λ 0 / 0.5 / 0.8 / 0.95 | potential of the code, λ 0 / 0.5 / 0.8 / 0.95 |
|---|---|---|
| 5-30° (side 1000) | +0.132 / +0.051 / −0.007 / −0.005 | +0.087 / +0.031 / −0.006 / −0.005 |
| 30-90° | +0.122 / +0.100 / +0.038 / +0.010 | +0.025 / +0.038 / +0.016 / −0.002 |
| 90-180° | +0.104 / +0.083 / +0.039 / −0.000 | +0.001 / −0.002 / −0.003 / −0.008 |
| 5-30° (side 550) | +0.109 / +0.057 / +0.014 / −0.015 | +0.102 / +0.069 / +0.029 / +0.002 |
| 30-90° | +0.109 / +0.103 / +0.057 / +0.018 | +0.039 / +0.049 / +0.027 / +0.011 |
| 90-180° | +0.060 / +0.060 / +0.037 / +0.002 | −0.010 / −0.003 / +0.002 / −0.005 |

- Two causes compound. Saturation: with the code's potential the gesture toward an enemy 90-180° off has no credit at any
  horizon. Horizon: with either potential the credit is nil at the training λ 0.95 —
  $\hat A^{shape}_t = -P_t + \gamma(1-\lambda)\sum_l (\gamma\lambda)^l P_{t+l+1}$, so a gesture is paid by the future average of
  P over ≈ 19 decisions (0.7 turn of the sweep), which a 1.5° shift of the phase does not change (one unit of z closes 1.5°,
  the sweep's own step has an sd of 13°).
- « Nearest-enemy potential » alone is refuted as a sufficient remedy (credit −0.000 to +0.018 at λ 0.95); with λ 0.5-0.8 the
  credit appears in every band (+0.04 to +0.10).
- Trigger credit vs horizon (corr of fire − p_fire with the GAE of the probe's critic, aligned < 5° and < 100 m, n 1 926,
  floor 0.023): λ 0 / 0.5 / 0.8 / 0.95 = +0.026 / +0.074 / +0.073 / +0.044 (side 1000), +0.084 / +0.117 / +0.097 / +0.057
  (side 550): not lowered by a shorter horizon.
- Run 561 s33 (mask-trained shared panorama encoder, export `save_33_side1000_e2knee15`): μ turns toward the nearest enemy at
  0.50-0.52 beyond 30° off (0.59-0.65 within 30°), as 562: an encoder carrying the bearings was not enough (its in-run
  quality was not decoded).
- Limits: on-policy trajectories of a sweeping policy, potential term alone (event noise and the critic not included), one
  checkpoint, one seed. The oracle 45° of §2 locks on the nearest enemy in its field, far ones included, and never sweeps: its
  ×1.2-1.4 does not measure « sweep + perfect brake », and the 360° / 45° gap does not isolate the panorama's information.

## Reading of the four measurements

Measured links: the event reward pays turning to the nearest enemy wherever it is (×2.1-2.7 hits with the agent's trigger, §2);
the actor's turret ignores where the panorama says the enemies are (§4); without the rotation the alignments disappear (÷5-7,
§3); the rotation speed grows with the curriculum bound (§1); the per-decision credit of turning toward an off-field enemy is
nil (potential: −0.0003 to +0.0008 at 90-180° off a < 60 m enemy; events: within ±0.04, `run.md`).

Chain (the last link is inferred, not tested by intervention): panorama not read ⟹ an enemy outside the main field does not
exist for the turret ⟹ rotating is the only source of alignments ⟹ the reward keeps the rotation (÷5-7 without it) and speeds it
up as enemies get sparser ⟹ sweep at every range, brake only on a target entering ±30° under 60 m. §5 locates the loss: the actor's
panorama encoder carries no enemy information (= untrained). Inferred, untested: the policy gradient never asks it to, since the
off-field turn has no credit while the encoding is empty, and the encoding stays empty while the turn is never made.
One checkpoint for §2-4, one seed, train rules.
