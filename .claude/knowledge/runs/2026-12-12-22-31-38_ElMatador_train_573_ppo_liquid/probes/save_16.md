# train_573 save_16 — probe, side 500, 16 episodes, sampled (2026-12-13 11:57–12:06)

- Index 432 k, frontier bin 1 (bin 2 opens 436 k). Binary `build/` of 2026-12-12 22:17 (HEAD `577a92d8`): `heading_lead.cpp` edited 22:16:23 with the cubic jump, object built 22:16:31 ⟹ equals the run's inference code (`60b3885b`); script check: no inference diff. GPU shared with the 573 training.
- Off-field share (protocol quantity; nearest < 150 m, all decisions, $|\text{yaw}|$ bands; definition reproduces M41 on 571 s48: 0.349 / 0.060 / 0.591):

| save | < 22.5° | 22.5–39.6° | > 39.6° ↓ |
|---|---|---|---|
| 573 s16 | 0.361 ± 0.018 | 0.084 ± 0.004 | **0.555 ± 0.017** |
| 571 s19 (side 500 truegeom, 8 ep) | 0.307 ± 0.021 | 0.065 ± 0.002 | 0.629 ± 0.021 |
| 571 s10 (side 300) | 0.332 | 0.068 | 0.600 |
| 571 s48 (side 500, 32 ep) | 0.349 | 0.060 | 0.591 |

  −4 to −7 points vs 571 (−2.7 se vs s19), short of the protocol's −10; zoom on 100 % of decisions as in 571.
- Reserve (`reserve_reading.py` vs 571 s19 side 500): emptied by 10 s 0.32 vs 0.56 (−4.9 se), dry among living at 30 s 0.73 vs 0.94 (−5.6 se), first empty median 11.4 vs 5.4 s, hit / shell 0.330 vs 0.317 (+1.1 se), off-axis armed trigger 0.067 vs 0.128 (−3.9 se), shots ≥ 20° off 0.116 vs 0.147 (−2.6 se). One seed, different saves (432 k vs 535 k).
- Heads: σ canon_o median 0.24 (p10 0.04, p90 0.46), |μ| canon_o 0.20, no saturation; σ canon_x 0.32, canon_y 0.23.
- Trigger: aligned & close 0.76 (n 200, noise), off-axis 0.064, ratio 11.9; turret < 5° 0.387.

## Acquisition, panorama use, shot range (existing exports, scratch `find_range.py`, < 1 min)

Nearest < 150 m; « toward » = per-decision drop of |yaw| on consecutive decisions of the same nearest (distance jump < 5 m), mean ± se over episodes; includes enemy and chassis motion, comparable across runs only. Sign: corr(μ, sign yaw) < 0 = toward (μ canon_x −0.45 at 5–22.5°).

| |yaw| band | 573 s16 toward (°/dec) | 571 s19 | 571 s48 | 573 corr(μ_o, side) | 573 corr(μ_x, side) |
|---|---|---|---|---|---|
| 0–5° | −2.16 ± 0.09 | −1.02 | −0.73 | −0.20 | |
| 5–22.5° | 0.32 ± 0.10 | −0.05 | 0.60 | −0.38 | −0.45 |
| 22.5–39.6° | 0.90 ± 0.11 | 0.33 | 0.35 | −0.20 | −0.13 |
| 39.6–60° | 0.12 ± 0.09 | 0.31 | 0.19 | +0.01 | −0.02 (39.6–90) |
| 60–90° | 0.47 ± 0.07 | 0.25 | 0.18 | −0.07 | |
| 90–180° | 0.91 ± 0.04 | 0.71 | 0.41 | −0.02 | −0.03 |

- Panorama not read for the direction: beyond 39.6° (seen by the panorama only, zoom on 100 %) neither $\mu_o$ nor $\mu_x$ depends on the enemy's side (|corr| ≤ 0.07, sampled jump toward 0.48–0.51 = chance); inside the main view both point toward it. $|\mu_o|$ 0.25–0.29 and $|a_o|$ 0.31–0.33 in every band: side-blind jumps.
- Off-field entries: an enemy beyond 40° reaches the field (< 22.5°) in 0.90 of cases, median 2.2 s (571 s19 0.82 / 3.3 s, s48 0.68 / 3.6 s) — consistent with a side-blind random walk of the jump, not with an informed turn.
- On target the gun leaves faster: 0–5° band −2.16 vs −1.02 / −0.73 °/dec; turret < 5° of the nearest 0.19 vs 0.215 / 0.242 — matches the weaker game « armed within 5° » (0.15 vs 0.20–0.33).
- Shot range (shots from step 10, distance of the aimed target): median 120 m (571 s19 109, s48 123), > 100 m 0.57 (0.57 / 0.60), > 150 m 0.43 (0.38 / 0.41) with hit / shell 0.17 (0.13 / 0.15); 0–60 m 0.64, 60–100 m 0.51, 100–150 m 0.22. Game: impacts on the player median 52 m (571 s48 74 m, 570 s19 40 m), > 100 m 0.10.

## Why the jump does not turn toward the off-field side: its credit at s16 (existing export, < 1 min)

`turn_credit_decomposition.py` on the s16 export with the canon_o columns renamed to canon_x (scratch copy `o16.csv`):
$z = (\operatorname{atanh} a_o - \mu_o)/\sigma_o$ signed toward the nearest; slope per σ of jump noise; trainer advantage
$\hat A$ = norm(GAE(r/σ_R, critic) + c F/σ_R), σ_R 2.945. Known answer met: in view armed $\Delta|\text{yaw}|_1$ −2.13°/σ (−18.6 se).

| cell (nearest 30–150°) | n | $\Delta|\text{yaw}|_1$ / $_{10}$ / $_{30}$ (°/σ) | adv slope (se) | gae (se) |
|---|---|---|---|---|
| 0–60 m armed | 8 432 | −2.56 / −2.50 / +0.80 | +0.064 (+2.8) | +2.6 |
| 0–60 m dry | 16 470 | −1.91 / −1.76 / −0.05 | +0.007 (+1.5) | +0.9 |
| 60–100 m armed | 24 670 | −2.92 / −2.92 / −0.02 | +0.020 (+2.2) | +1.8 |
| 60–100 m dry | 35 657 | −2.76 / −2.69 / −0.08 | +0.003 (+1.7) | −0.3 |
| 100–200 m armed | 13 595 | −3.50 / −3.73 / −0.30 | +0.012 (+2.7) | +1.9 |
| 100–200 m dry | 39 777 | −3.11 / −2.56 / −0.18 | +0.002 (+2.9) | −1.5 |

Off-field 60–200 m every row: corr($z$, $\hat A$) +0.0097.

- A jump toward the off-field nearest moves the gun (−2.5 to −3.5°/σ at the next decision, still there at 10 decisions)
  and is gone by 30 decisions (|Δ| ≤ 0.8°/σ, within 1.2 se) — the gesture does not last 3 s.
- It is credited, weakly: corr ≈ 0.01–0.06 on armed rows (+2.2 to +2.8 se per cell), ≈ 0.002–0.007 on dry rows, which are
  59–75 % of off-field rows (reserve dumped). Same order as the yaw's off-field credit during learning (M46: s4 0.020,
  s8 0.007), far below the 0.06 of sparse imposed held jumps (M52). By M50 ($\Delta_{head} \approx \rho\,\times$ oracle step),
  the μ_o row moves toward the side at ≈ 1 % of a clean step ⟹ consistent with corr(μ_o, side) 0.01–0.07.
- Open: whether the side is readable in the head inputs at s16 (M47: 0.73 at s4, 0.62 at s48 for 571) — needs a
  `--features` export.

## Is the off-field side readable by the head at s16? (2026-12-13 17:42–18:00, G7 « Lancer »)

Sampled probe s16, side 500, 32 episodes, `--features` + `--panorama_features` (export `save_16_side500_feat`, same binary).
Rule written before: head-input side AUC ≥ 0.60 ⟹ the side reaches the head, the block is the weak credit; at chance ⟹
the panorama is not wired to the head. `panorama_bearing_decoding.py` (side, |yaw| 30–150°, CV by tank-episode) + scratch
AUC of $-\mu$ alone (sign: toward = negative, §credit).

| side AUC, off-field nearest | n | panorama enc. | head inputs | main view | $\mu_o$ alone | $\mu_x$ alone | shuffled |
|---|---|---|---|---|---|---|---|
| 0–60 m | 47 793 | 0.725 | **0.684** | 0.513 | 0.558 | 0.512 | 0.497 |
| 60–100 m | 114 722 | 0.625 | **0.586** | 0.505 | 0.511 | 0.499 | 0.506 |
| 100–200 m | 94 577 | 0.580 | **0.564** | 0.519 | 0.510 | 0.477 | 0.493 |

- Controls met (shuffled 0.49–0.51; main view blind 0.51–0.52).
- < 60 m: side in the head inputs (0.68 ≥ 0.60), $\mu_o$ reads 0.56 of it ⟹ block between head inputs and $\mu_o$: the weak
  credit (corr 0.01–0.06, §credit; M50 mechanism) — same pattern as 571 s4 (M47: 0.72 / μ 0.55).
- 60–200 m (78 % of rows): the panorama encoding itself carries the side weakly (0.63 / 0.58; 571 s4 at side 300: 0.77 at
  60–100 m) and the head inputs less (0.59 / 0.56) ⟹ at range the side is barely in the representation; nothing for $\mu_o$ to read.
- One seed, train rules, one save; panorama AUC at side 500 vs 571's side 300 not equal-condition.

## The sampled-trigger leak carries the training-rule dump (existing export, < 10 s)

Export `save_16_side500_feat` (32 episodes, sampled), shots merged with `p_fire` at `fire_step`; M54's accounting
(reserve 10, −1 per shot, +2 × hits per landed shell, cap 30, emptied = reserve ≤ 0), policy unchanged.
« Leak » = shot fired while the policy's own `p_fire` < 0.5 (a deterministic trigger would not fire).

| | value |
|---|---|
| shots per tank-episode | 21.6 |
| leak share / off-axis (≥ 5°) share / both | 0.41 / 0.35 / 0.24 |
| hit / shell, leak vs confident | 0.10 vs 0.49 |
| emptied: policy / without leak / without off-axis / without leak off-axis | 0.68 / **0.02** / 0.04 / 0.07 |

- The reserve emptied under training rules is the sampling of a trigger the policy itself puts under 0.5: removing
  those shots takes emptied 0.68 → 0.02. Explains game (deterministic) dry at 30 s 0.28 vs sampled-probe 0.73.
- Leak shots hit 0.10 ≈ the break-even hit rate of a shell measured on 571 s48 (0.09–0.17 at $\gamma$ 0.998) ⟹ under the
  objective they are nearly free, so nothing pushes `p_fire` lower there.
- Accounting only (kept shells would be fired later, not modelled); one save, one seed, train rules.

## Does the objective penalise the leak shots, and does the horizon change it? (existing export, < 1 min)

Scratch `leak_credit.py` on `save_16_side500_feat`: leak states = armed, step ≥ 10, `p_fire` < 0.5 (n 122 549, fired 0.067);
slope of the trainer advantage (critic of the run, $\lambda$ 0.95) and of the critic-free return on $u$ = fire − `p_fire`.

| $\gamma$ | advantage slope | critic-free return slope |
|---|---|---|
| 0.998 | −0.056 (−3.6 se) | −0.042 (−3.7 se) |
| 0.9995 | −0.057 (−3.6 se) | −0.053 (−3.7 se) |
| 1 | −0.057 (−3.6 se) | −0.058 (−3.7 se) |

- The objective already says « do not fire » in leak states (−3.6 se), weakly: per-sample correlation ≈ −0.014. The
  leak is not unpriced; it is learned away slowly (CSV `fire` 0.95 → 0.39 shots/s from 137 k to 458 k).
- Horizon: same push from $\gamma$ 0.998 to 1 ⟹ **lever « longer horizon » fails its removal test for the leak** (limit value
  changes nothing).
- Same regime as the jump: a correct but tiny per-decision credit. Marker: leak share and `p_fire` off axis at s32 / s48.

## Is a dry tank vulnerable, and does a reserve potential punish waste? (existing exports, < 1 min each)

The developer: « il faut donc punir le gaspillage d'obus […] on dirait qu'il s'en fiche de ne plus avoir d'obus et de se retrouver vulnérable ».

Death rate (deaths / tank-min, step ≥ 10) by the arena's armed share at the same decision, own reserve dry vs armed:

| arena armed share | 573 s16 sampled armed / dry | 571 s48 side 500 deterministic armed / dry |
|---|---|---|
| 0–0.2 | 0.07 / 0.06 | 0.00 / 0.05 |
| 0.2–0.4 | 0.32 / 0.41 | 0.10 / 0.23 |
| 0.4–0.6 | 0.79 / 0.73 | 0.46 / 0.58 |
| 0.6–1 | 2.03 / 2.32 | 1.91 / 1.24 |

- **Premise refuted under training rules**: own dryness does not raise the death rate at equal arena state; deaths follow how many
  *others* are armed (×30 from the lowest to the highest band). A dry tank loses only its future kills, which the critic
  prices at ≈ 0.054 per shell (571 s48) — the « s'en fiche » is the objective's correct reading of this game's rules.

Reserve potential (candidate): one-step $F_{res} = c\,p\,(\gamma\,n_{t+1} - n_t)/\sigma_R$ added to the actor advantage only
(as the aim shaping), $n$ = shells, $p$ = 0.054; scratch `reserve_potential.py`, corr of the advantage with fire − `p_fire`:

| c | leak states (`p_fire` < 0.5) | aligned < 2° | off-axis ≥ 20° |
|---|---|---|---|
| 0 (run) | −0.010 (−3.6 se) | +0.004 (+0.5 se) | −0.013 (−2.5 se) |
| 1 | −0.011 | +0.004 | −0.014 |
| 3 | −0.012 | +0.002 | −0.016 |
| 10 | −0.017 (−6.1 se) | −0.001 | −0.022 |

- **Discarded lever (M6)**: at ×10 the shell's price the leak credit grows only ×1.7 and good aligned shots lose their (already
  null) credit; at the proposed value nothing moves. A punishment strong enough to matter is a fire cost (removed 2026-11-07,
  refused 2026-11-09).
- Common to the jump, the leak and the aligned shots: the per-decision credit of the trigger is ≤ 0.02 in correlation —
  even an aligned shot is not credited (+0.5 se). The cause is upstream of any punishment: the noise of the advantage per decision.

## Where the per-decision noise comes from: timescale of the credit (existing export, < 1 min each)

- Shell flight is short (aligned shots: median 2 / 3 / 4 / 5 decisions at 0–60 / 60–100 / 100–150 / > 150 m, p90 ≤ 12) ⟹
  the hit lands well inside the GAE window ($\lambda$ 0.95); not a cause.
- Aligned < 2°, < 100 m (n 4 612, fired 0.76): no credit for firing at any $\lambda$ (0.95 / 0.99 / 1: corr +0.011 / −0.009 /
  −0.010, all < 1 se) — underpowered (se ≈ 0.015); 0.59 of the not-fired aligned decisions fire within the next 3.
- Block test: corr of the summed exploration noise over the next $k$ decisions with the critic-free return ($\gamma$ 0.998):

| $k$ (decisions) | 1 | 3 | 10 | 30 |
|---|---|---|---|---|
| leak trigger (n ≈ 120 k) | −0.010 (−3.7 se) | −0.016 (−5.7) | −0.024 (−8.2) | **−0.035 (−12.0)** |
| heading jump toward off-field, armed, < 200 m (n ≈ 95 k) | +0.001 (+0.4) | +0.003 (+0.8) | +0.006 (+1.9) | +0.004 (+1.1) |

- Leak: the cost of a wasted shot is spread over seconds; read over 3 s its signal is 3.5× the one-decision signal ⟹ the 0.1 s
  decision cadence dilutes the trigger's credit (lead for a coarser trigger timescale, observational).
- Jump: no return signal at any timescale up to 3 s (its earlier credit was the aim potential's) ⟹ turning to an off-field
  enemy does not pay in events within the episode horizon read here; not a cadence effect.

## Removal test of a slower trigger cadence (existing export, accounting replay, ≈ 1 min)

Candidate: the fire head sampled once every $K$ decisions, the drawn « fire » spends one shell at the first armed decision of
the block (at most one shell per block). Replay on `save_16_side500_feat`, policy unchanged: `p_fire` at the block start,
hit probability by (best angle, distance) cell from the export's shots, refund +2 three decisions later; one draw.

| $K$ | emptied | shots / tank | leak shots | aligned < 2° shots |
|---|---|---|---|---|
| 1 (known answer: 0.68) | **0.37 — not met** | 17.7 | 7.2 | 5.2 |
| 5 | 0.03 | 6.6 | 2.2 | 2.1 |
| 10 | 0.00 | 3.4 | 1.1 | 1.1 |
| 30 | 0.00 | 1.2 | 0.4 | 0.4 |

- Known answer not met (0.37 vs exported 0.68): the replay is not a valid instrument for the emptied share.
- Structural, independent of that: one shell per block caps the fire rate at $1/(K \times 0.1\,\text{s})$ and cuts aligned shots
  in the same proportion as wasted ones (5.2 → 1.1 at $K$ 10) ⟹ the candidate is a fire-rate limit (refused 2026-10-25,
  2026-11-09), not a removal of the cause; **not proposed**. Holding the trigger's noise over a block instead keeps the rate
  and the expected waste, only makes the credit block-level: correlated exploration noise (removed 2026-11-21).
- Stopping point of this investigation: no candidate passes; a per-shot cost in the reward (removed 2026-11-07 after ≥ 10
  attempts) re-opens only on the developer's typed request.

## Is the reward misformulated for the dump? (existing export, < 1 min each)

The developer: « c'est que mon reward est mal formulé ou qu'il y a un problème ». Reward at `60b3885b`: per tank
$r = 3\,d_{dealt} + k - d_{recv} - D$ ($d$ = health fraction, kill $k$ = +1, death $D$ = 1; hit ×3 since `34d2928d`
2026-11-10, no decision row); all-dry ⟹ living tanks truncated with next value 0 (correct: no hit possible any more);
max steps also cut at 0. Positive part = 0.71 of $\sum|r|$.

Reweighting by sign ($r^+ \approx 3d_{dealt} + k$, $r^- \approx -d_{recv} - D$; scratch `reweight.py`), critic-free return
$\gamma$ 0.998, corr with the trigger's exploration noise:

| weighting | leak, 1 decision | leak, 3 s | aligned < 2°, 1 decision |
|---|---|---|---|
| current (hit ×3, received ×1) | −0.010 (−3.7 se) | −0.035 (−12.0) | −0.008 |
| symmetric (hit ×1, received ×1) | −0.006 (−2.0) | −0.019 (−6.6) | −0.011 |
| survival ×3 (hit ×3, received ×3) | −0.006 | −0.019 | −0.011 |
| limit: survival only | **+0.005 (+1.8)** | **+0.018 (+6.3)** | −0.013 |
| limit: hits only | −0.013 (−4.4) | −0.042 (−14.4) | −0.005 |

- Weighting survival more makes waste *less* punished; under survival alone waste is credited. The lever « price
  vulnerability more » fails its removal test in the wrong direction. Waste is punished through lost future hits only.
- Survival-only credit is not the all-dry cut: it is present with > 300 decisions left (+0.015, +4.7 se). Per-decision split
  by distance (damage received in the next 3 s after a leak decision: hit / miss / none) shows no protective effect of a
  missed shot (< 60 m −0.177 / none −0.158; 60–100 m −0.088 / −0.082) ⟹ mechanism of the block reading unresolved
  (survival-in-window selection of the 3 s block is a candidate); not used.
- Reading with 571's oracle-gun result (one tank in four laid by an oracle: 4.61 late hits vs 0.21, never dry): a kept
  shell is cheap because the policy rarely finds and hits a target later; the dump follows from that, not from a missing
  reward term.

## Where a kept shell's later use is lost, and what the heading jump does on target (existing exports, < 10 s each)

Armed decisions after 30 s (step ≥ 300), side 500 sampled, by shot opportunity (line of sight not checked):

| class | 573 s16 (n 34 472, armed 0.11 of late decisions) | 571 s48 (n 56 348, armed 0.15) |
|---|---|---|
| nearest < 150 m off the zoomed field (≥ 22.5°) | **0.685** | 0.415 |
| no enemy < 150 m | 0.151 | 0.444 |
| in field, gun > 5° off | 0.091 | 0.072 |
| gun within 5° of a target | 0.073 (target median 245 m, 0.74 beyond 150 m) | 0.070 (238 m) |

- A kept shell finds no use late mainly because the nearest enemy is off-field: the turn is the bottleneck of a shell's worth.

Heading jump $180°\,|o|^3$ at s16: sampled median 3.1°, p90 41.7°, ≥ 30° on 0.156 of decisions ($\sigma_o$ median 0.22);
off-field nearest median |yaw| 108° needs $|o|$ ≈ 0.84 = 2.6 $\sigma_o$; a sampled jump lands it in the field (toward, within
22.5°) on 0.024 of off-field decisions. **On target** (best target < 5°, < 150 m, armed, n 25 032): the sampled jump exceeds
5° on **0.311** of decisions (> 10°: 0.232), the mean jump (deterministic, game) on **0.278** ⟹ the gun stays on target ≈ 3
decisions (0.3 s). Explains the 0–5° band leaving at −2.16°/decision and the game's lower « armed within 5° » (0.15 vs 0.20–0.33).
- Lead: a full-range (± 180°) heading action decided every 0.1 s leaks large jumps everywhere — through its noise and
  through its mean — spoiling holding and diluting the off-field turn's credit (side-blind, §credit).

## Environment audit: action, environment, reward outside the network (2026-12-13 evening, existing exports, nothing launched)

The developer: « cherche la root cause (action, env, reward), bref dans tout ce qu'il y a autour », the heading jump suspected
to be a patch. Code read at HEAD `75c877a6` (`arenai_core`, `arenai_model/src/tank`, `arenai_agent/src/core`, `train.cpp`,
`heading_lead.cpp`); scratch scripts `env_audit.py`, `shell_worth.py`, `noise_bins.py`, `det.py`, `far.py`, `where.py`,
`frames.py`, `pano.py` (each < 20 s). **No defect found in the code** (shell leaves along the observed axis, reward counted
once at landing, cooldown 4 frames = one shot per 2 decisions, all-dry cut correct).

New fact, spawn: every tank is created unrotated and `GunLaying` starts at world yaw 0 ⟹ **all guns point north (+z) at the
first decision** (573 s16: gun world heading mean 0.3°, sd 10.7°). Enemy in the zoomed field (best angle < 22.5°) at step 0 by
z-position third: south 0.98 / middle 0.95 / north 0.30 (overall 0.745); every target is first seen from behind.

Where training decisions go (573 s16, side 500, sampled, 32 episodes, 534 889 living rows): dry 0.686; armed with a living
enemy in the zoomed field 0.241; armed with none in the field 0.073. By time: dry 0.02 / 0.21 / 0.48 / 0.74 / 0.90 / 0.94 at
0–5 / 5–10 / 10–20 / 20–40 / 40–80 / 80–200 s. Shots: 0.63 of shots and 0.69 of hits before 10 s, hit / shell 0.40 → 0.21
(0–10 s → after 40 s); rows after 40 s = 0.49 of decisions for 0.03 of hits. Tank-lives: 0.69 go dry, first dry median 11.9 s,
life median 46 s, 0.67 of a dried tank's life spent dry.

Shell budget per tank-episode by what was on the gun axis at the shot (reserve 10, −1 per shot, +2 per hit):

| shot class | 571 s48 deterministic (8 ep) share / hit / net shells | 573 s16 sampled (32 ep) share / hit / net shells |
|---|---|---|
| living target < 100 m within 5° | 0.37 / 0.67 / **+2.36** | 0.34 / 0.65 / **+2.19** |
| living target ≥ 100 m within 5° | 0.46 / 0.37 / −2.30 | 0.31 / 0.29 / −2.75 |
| wreck within 5°, no living target within 5° | 0.04 / 0.02 / −0.71 | 0.04 / 0.09 / −0.70 |
| nothing within 5° | 0.14 / 0.07 / −2.23 | 0.31 / 0.15 / −4.60 |

By distance of the best-aligned target, every shot, 571 s48 deterministic: hit / shell 0.62 / 0.39 / 0.23 at < 100 / 100–150 /
> 150 m (net +0.24 / −0.22 / −0.54 shell per shot). By gun-to-target angle at the shot, 150–250 m: 0.66 / 0.51 / 0.28 / 0.11
at 0–1 / 1–2 / 2–3 / 3–5°; the trigger there is nearly flat in the angle (`p_fire` 0.26 / 0.18 / 0.17 / 0.11) while at
60–100 m it is graded (0.80 / 0.68 / 0.57 / 0.37).

- **Reading** (structural, every number above or already recorded): the rule keeps a reserve only above hit / shell 0.5
  ($\Delta = 2h - 1$); the reward charges a miss nothing but the shell, priced ≈ 0.05 raw against 0.48 per hit (571 s48,
  M-notes) ⟹ firing pays from $h^\ast \approx 0.09$. Shots with $0.09 < h < 0.5$ are paid by the reward and drain the
  reserve: these are the far shots (0.23–0.39). « Empties the reserve » and « aims badly from far » are the same shots.
  Once dry (0.69 of decisions) no aim action changes the return, and the armed-with-nothing-in-field situation is 0.07 of
  decisions ⟹ the off-field turn is practised on a sliver. Loop: far miss → dry → no practice → far miss.
- Trigger noise is not the cause of the dump: 571 s48 deterministic vs sampled first dry 10.4 vs 10.8 s, dry share 0.64 vs
  0.73 (already in 571 `probes/save_48_sto_det.md`). The accounting « without leak shots emptied 0.68 → 0.02 » above ignores
  that the wanted shots of 571 deterministic alone hit 0.42 < 0.5; in 573 s16 sampled the wanted shots (`p_fire` ≥ 0.5) hit
  0.53, noise shots 0.41 of shots at 0.12.
- The heading jump acts on none of these links (and breaks the hold on target, section above).
- Not established: that removing the 0.09-vs-0.5 gap makes the policy learn far aim or the off-field turn (no evaluator run);
  the two environment places that set the gap (a price for a missed shot in the reward; the recharge rule) are refused
  levers (`docs/decisions.md` 2026-11-06 / 11-07 / 11-09) — reported to the developer, not proposed.
- Lead not measured: the vision is a third-person `CollisionCamera` (12 m behind, 2.4 m above the gun, optical axis crossing
  the gun axis 60 m ahead); pulled in by the ground it shifts the gun axis by up to ≈ 1.7° in the image. Gun raised > 15° /
  > 20° above the chassis plane on 0.115 / 0.048 of armed decisions (571 s48 det) — camera distance is not exported.
- Real images re-read (570 s36 dumps): main view, a target at 150–270 m is ≈ 12 × 5 px; panorama, a living enemy is ≈ 40 × 15 px
  at 45 m, ≈ 10 × 4 px at 90–125 m, ≈ 5 × 2 px or hidden by relief at 165–265 m, among decor objects and hatched debris of
  the same size (consistent with the side AUC 0.73 / 0.63 / 0.58 above).

## Removal test of a miss cost in the reward (2026-12-13 night, existing exports, nothing launched)

The developer re-opened the lever (typed: « je rouvre le coût du tir raté dans la récompense »; refused 2026-11-07 / 11-09).
Candidate: $r' = r - m$ per shell that lands without a hit; $g$ = 0.48 mean raw reward of a hit; static break-even
$h^\ast = m/(g+m)$, $m = g$ ⟹ 0.5 = the reserve's own threshold (limit value; beyond it the reward would forbid shots the
reserve can afford). Scratch `miss_cost.py` (critic-free return, $\gamma$ 0.998, slope on $u$ = fire − `p_fire`, armed and
able to fire, step ≥ 10, mean ± se of per-episode slopes), `kept_shell.py`, `converge.py`; each < 5 s. Thresholds were not
written before the reading (stated as such): reading rule used = credit of firing ≤ −2 se on the symptom shots, ≥ 0 on near shots.

Credit of firing (se) at $m$ = 0 → 0.16 → 0.48:

| cell (best-aligned living target) | 573 s16 sampled, 32 ep | 571 s48 sampled, 8 ep | 571 s4 side 300, 70 ep (`p_fire` flat 0.55) |
|---|---|---|---|
| near < 100 m, gun < 2° (hit 0.72–0.80) | −0.3 → −0.0 → +0.8 | +0.4 → +0.6 → +0.8 | +2.8 → +3.3 → +2.6 |
| far ≥ 100 m, gun < 1° (hit 0.38–0.52) | −1.2 → −1.1 → −0.4 | +1.2 → +1.9 → +4.6 | +1.8 → +1.5 → −0.1 |
| far ≥ 100 m, gun 2–5° (hit 0.17–0.22; 0.19–0.20 of shots) | −2.0 → −2.5 → −2.6 (slope −0.135 → −0.138) | +2.2 → +1.9 → +0.6 | −0.5 → −0.7 → −0.6 |
| nothing within 5° (hit 0.06–0.14; 0.25–0.52 of shots) | −2.1 → −4.0 → **−6.1** | +0.4 → −0.5 → **−4.1** | −2.7 → −3.6 → −3.2 |

- **Symptom shots (far, misaligned): not turned.** At the limit value the credit is unchanged at 573 s16 and goes from
  « fire » to neutral at 571 s48 ⟹ **removal test failed on that population**; lever reported discarded (M6), not put as an
  option. Shots at nothing: clearly discouraged (observational slope). Near shots keep a non-negative credit.
- **What remains at the limit** (`kept_shell.py`): a shell kept on a far 2–5° decision is fired again in 0.96 / 0.94 / 0.97 of
  cases (573 s16 / 571 s48 / 571 s4), median 0.9 / 1.8 / 0.1 s later, and that later shot hits 0.17 / 0.16 / 0.22 against
  0.23 / 0.19 / 0.19 for the shot now ⟹ on a finite reserve that is spent anyway a miss cost is a tax ($\Delta$credit
  $\approx -m\,(\bar h_{later} - h_{now})$), it prices « now or a second later », not « fire or keep ».
- **Why later is no better** (`converge.py`, armed, gun 2–5° off the best-aligned living target, start median 3.0–3.4°):
  571 s48 deterministic, after 1 s median 2.9 / 3.1 / 3.4° at 60–100 / 100–150 / 150–250 m, after 3 s 3.3 / 3.3 / 3.8°;
  within 1° after 1 s 0.09 / 0.08 / 0.06; sampled 571 s48 the same (2.9 / 3.1 / 4.0°), 573 s16 worse (3.5 / 4.6 / 4.6°).
  The gun does not close the last 3° at any range (turret rate 180°/s): near targets tolerate it, far ones do not. « Best
  target » may change identity between the two instants (32 tanks): the reading is « within 1° of any living enemy ».
- Early training (571 s4): no cell's credit moves with $m$ (a kept shell is re-fired 0.1 s later) ⟹ no trigger extinction
  predicted by this reading. Corrected 2026-12-13: the extinctions of runs 465 / 471 / 487 happened under scarcity
  without refill (timeline note, era 1), so history contradicts « no extinction »; the reading only says the one-decision
  credit does not show it. No export at save_0 was used here (571 `save_0_side300_sto` exists).
- Consequence for the audit section above: the 0.09-vs-0.5 gap is arithmetic of the rules, but it is not what holds the
  loop; the link that holds it is the gun not finishing its lay, so that waiting never improves the shot.

## Reward variants with the heading-jump gesture (2026-12-14, `reward_redesign_replay.py` / `held_gesture_credit.py --axis canon_o`, no launch)

Developer's question: re-test the reward variants with the heading command. Export `save_16_side500` (sampled). Noise $z$ = heading-jump noise signed toward the nearest (sign from the yaw change 5 decisions later; one σ moves the gun 2.6–3.5° vs 0.5° for the yaw rate noise). Credit in se on the critic-free λ-return; terms as in the 574 note `probes/limit_dense_credit.md`.

| cell (armed) | yaw-rate noise: real / lay | heading jump: real / armed / lay / mix 1,1,1 | heading jump held: W10 / W30 (real) |
|---|---|---|---|
| turn off-field 0–60 m | −0.5 / +0.7 | **+2.7** / −0.5 / **+2.4** / **+2.7** | +4.9 / +5.2 |
| turn off-field 60–100 m | +1.1 / +0.1 | +1.3 / +0.2 / **+6.2** / **+3.2** | +1.7 / +5.2 |
| turn off-field 100–150 m | −0.3 / −0.5 | +1.6 / −1.4 / **+2.8** / +1.2 | +4.3 / +7.6 |
| fine lay < 5°, 0–60 m | +0.5 / +0.2 | **+2.5** / **+2.4** / **+2.5** / **+3.0** | +4.1 / +2.3 |
| fine lay < 5°, 60–100 m | +0.9 / +0.2 | +1.7 / **+3.1** / −0.2 / +1.0 | +7.0 / +5.0 |
| fine lay < 5°, 100–150 m | −0.6 / +0.2 | −1.7 / −0.7 / −1.0 / −1.4 | **−3.7 / −3.3** |
| fire ≥ 20° off (fire noise) | — | +0.2 / **−13.1** / +0.1 / −3.1 | — |

Reading: with the heading jump, the turn toward an off-field enemy is credited at every distance once the reward pays the laid gun (`lay` +2.4 / +6.2 / +2.8) or once the jump is held (+4.3 to +7.6); fine lay under 60 m is credited by every term; fine lay at 60–100 m only by `armed`; fine lay at 100–150 m is **punished** by every term (jump noise near the target, cf. 0.31 of on-target decisions jumping > 5°). Removal test over all symptoms: not passed (fine lay 60–150 m, far > 150 m and idle player not reached). One trained save (≈ 432 k); learning-phase saves need a binary at `60b3885b`.

### Learning-phase saves (2026-12-14 08:57–09:04, G7 « Compiler et sonder »)

Probe built at `60b3885b` in a scratch worktree (2 min, removed after), exports `outputs/train_573_ppo_liquid/probes/save_{2,4,8}_side300` (8 episodes, sampled, GPU shared with training 574). Heading-jump noise, credit in se:

| cell (armed) | s2: real / lay | s4: real / lay | s8: real / lay | s16 (side 500): real / lay |
|---|---|---|---|---|
| turn off-field 0–60 m | +1.3 / +1.2 | −0.8 / **+2.8** | −0.4 / **+4.0** | +2.7 / +2.4 |
| turn off-field 60–100 m | −1.5 / +0.8 (n 273) | +0.6 / +1.0 | +1.2 / **+2.4** | +1.3 / +6.2 |
| fine lay < 5°, 0–60 m | +0.4 / +0.4 | −0.6 / +0.9 | +0.2 / 0.0 | +2.5 / +2.5 |
| fine lay < 5°, 60–100 m | n 16 | −0.5 / 0.0 (n 128) | +1.3 / +0.7 | +1.7 / −0.2 |

Held jumps (W10 / W30) are unstable across saves (fine lay 0–60 m at s8 −3.9 / −7.1). Verdict: with the heading command, the laid-gun reward pays the turn from s4 on; **no term pays the fine lay during learning** (s2–s8 ≤ 1.8 se) ⟹ removal test not passed; the fine lay stays the open symptom, with the far aim and the idle player.

### Correction (2026-12-14 12:05)
Held-jump credits above used a row-independent se on overlapping windows (overstated); a second export of save_16 side 500 (`_comp`) gives turn 0–60 m −1.5 vs +2.7 and fine lay 0–60 m −0.6 vs +2.5 under the real reward: the s16 heading-jump readings do not replicate at 8 episodes. See the 574 note `probes/limit_dense_credit.md` § Correction.
