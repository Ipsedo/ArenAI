# 558 trigger collapse s14 → s21: where it lives (2026-11-28)

Side 1000 probes of s14 / s21 (`save_21.md`), same binary, stochastic, 4 episodes, training on the GPU.

1. Shape: fire logit falls ≈ 1.7 at every distance bucket of aligned (< 5°) states, gap to off-axis (≥ 20°) kept
   ≈ 4.5 (< 40 m: logit 0.23 → −1.53 while aligned hit/shell 0.76 → 0.92). Common offset shift.
2. Credit (`rl-hypothesis/scripts/fire_bias_gradient.py`, GAE γ 0.998 λ 0.95 from the probe critic and rewards):
   net $\sum_t A_t(a_t-p_t)$ on the fire logit, normalised by $\sum|\cdot|$: s14 +0.024 / +0.043, s21 +0.096 / +0.059
   (side 1000 / 550); $A$ when firing > $A$ when holding in nearly every aligned bucket. Under probe conditions the
   policy gradient pushes the trigger up. Caveat: fixed side, no curriculum mix.
3. Head: fire bias flat −0.033 / −0.044 / −0.056 / −0.046 / −0.043 at s11 / 14 / 17 / 21 / 48; $\|w_{fire}\|$
   0.73 → 2.11 (sharper readout).
4. Hybrids (fire row of `discrete.0` swapped, everything else kept):

| side 1000 | p_al (< 5°, < 40 m) | p_al < 5° | p_off ≥ 20° | det aligned |
|---|---|---|---|---|
| s14 | 0.556 (n 140) | 0.155 | 0.010 | 0.165 |
| s14 trunk + s21 fire row | **0.750** (n 146) | 0.157 | 0.009 | **0.815** |
| s21 trunk + s14 fire row | 0.211 (n 430) | 0.038 | 0.002 | 0.144 |
| s21 | 0.178 (n 545) | 0.046 | 0.002 | 0.025 |

Verdict: the collapse is in the trunk features $h$ (encoders + liquid cell), not in the fire head; s21's head on
s14's features fires as much or more. Since the fire PG pushes up (2), $h$ drifts along $-w_{fire}$ under other
gradients (continuous-action PG, aim-mask BCE through the CNN and $s$, panorama mask). Not yet isolated. Next cut:
swap the vision encoder (`vision_encoder.*`) and separately the liquid cell between s14 and s21.

## Cut 2 — vision encoder vs liquid cell (2026-11-28 19:20)

`vision_encoder.*` (CNN + mask 1×1) or `liquid.*` (cell `f`, recurrent weights, `to_output`) swapped, heads kept.

| side 1000 | p_al (< 5°, < 40 m) | p_al < 5° | p_off | det aligned |
|---|---|---|---|---|
| s14 + s21 vision | 0.683 (n 213) | 0.321 | 0.032 | 0.808 |
| s21 + s14 vision | 0.124 (n 453) | 0.025 | 0.002 | 0.084 |
| s14 + s21 liquid cell | 0.097 (n 250) | 0.032 | 0.004 | 0.048 |
| s21 + s14 liquid cell | **0.797** (n 229) | 0.309 | 0.028 | 0.865 |

Verdict: double dissociation — the collapse is in the liquid cell weights; the aim-mask vision encoder is exonerated
(s21's vision under s14's cell fires more than s14). Mixed checkpoints fire more off-axis (p_off ≈ 0.03 vs 0.002-0.010):
out-of-distribution, read only the direction. Gradients reaching the cell: actor PG of drive/canon (μ, σ), fire and
zoom heads, continuous entropy; not the aim-mask nor the panorama BCE (CNN / panorama only, $p$ detached). Lead, not
tested: zoom row anti-aligns with fire row as the collapse starts — cos(w_fire, w_zoom) +0.17 / +0.08 / −0.15 / −0.29 at
s14 / 17 / 21 / 30, p_zoom 0.67 → 0.84, so raising $z_{zoom}$ along $h$ lowers $z_{fire}$. Next evaluator: per-head
gradient attribution on the cell, $\langle \nabla_{\theta_{cell}} \bar z_{fire}, -\nabla_{\theta_{cell}} \mathcal{L}_k \rangle$ for
k ∈ {fire, zoom, μ/σ drive, μ/σ canon, entropy}, on probe rollouts at s14 → s21.

## Cut 3 — per-term gradient attribution on the liquid cell (2026-11-28 19:51)

`arenai_agent_trigger_gradients` (new probe, `5f3a41fe` + probe file): stochastic play, side 1000, 3 episodes = 18
rollouts of 300 steps; advantages as `compute_gae` (critic, return scaler, normalisation); chunks of 30 from the
stored actor hiddens; per term $J_k$ (row mean) ascent $d_k=\nabla_{\theta_{cell}}J_k$, projected as
$\langle \nabla_{\theta_{cell}}\bar z_{fire},\, d_k/\sqrt{v}\rangle$ with $v$ the run's Adam second moment; $\bar z_{fire}$ = mean
fire logit on armed rows with a target < 5°. Known-answer check: fire entropy ascent raises $z$ (18/18, cos +0.99).

| term (mean ± se, positive rollouts / 18) | s14 | s17 | s21 |
|---|---|---|---|
| entropy canon | −257 ± 3 (0) | −219 ± 2 (0) | −34 ± 1 (0) |
| entropy drive | −20 ± 1 (0) | −47 ± 0 (0) | −3 ± 2 (4) |
| PG drive | +2009 ± 1109 (13) | +7750 ± 3831 (13) | **−1787 ± 476 (2)** |
| PG canon | +2815 ± 2356 (10) | +1781 ± 2894 (11) | −413 ± 1179 (8) |
| PG fire | −801 ± 481 (6) | +467 ± 317 (11) | +1108 ± 512 (14) |
| PG zoom | +527 ± 281 (12) | +520 ± 235 (12) | −11 ± 53 (8) |
| total | +4274 ± 2551 (11) | +10250 ± 5736 (12) | −1139 ± 1355 (8) |

Verdict: entropy refuted as the growing cause (prediction « projection grows at s21 » false: −270 → −36). At s21 the
drive policy gradient is the only significant downward term (−3.8 se, 16/18 rollouts) while the fire PG pushes up:
the drive head's credit, through the shared cell, holds the trigger down. At s14 / s17 no term pushes down beyond
noise (drive PG +1.8 / +2.0 se): the onset (430-460 k, s15-s16) is not explained yet. Limits: fixed side 1000 (training
mixes D), single-term linearisation of a joint Adam step, 1-step chunks start from stored hiddens as the trainer.
Next: same probe on s15, s16, s18 to time the drive-PG sign flip against the collapse.

## Cut 3b — timeline s14-s21 (2026-11-28 20:12)

Same probe, $\bar z$ on aligned armed rows, Adam projection, mean ± se (positive rollouts / 18); CSV fire / kill at the save.

| save (index) | CSV fire / kill | PG drive | PG canon | PG fire | PG zoom | entropy canon |
|---|---|---|---|---|---|---|
| s14 (378 k) | 0.63 / 23.1 | +2009 ± 1109 (13) | +2815 ± 2356 (10) | −801 ± 481 (6) | +527 ± 281 (12) | −257 ± 3 (0) |
| s15 (405 k) | 1.75 / 21.4 | −1774 ± 1824 (8) | +2345 ± 2174 (11) | **−1048 ± 424 (5)** | +274 ± 151 (13) | −215 ± 2 (0) |
| s16 (432 k) | 1.42 / 18.3 | +433 ± 2000 (11) | +1054 ± 1849 (9) | +732 ± 554 (12) | +216 ± 166 (11) | −278 ± 2 (0) |
| s17 (459 k) | 0.09 / 15.4 | +7750 ± 3831 (13) | +1781 ± 2894 (11) | +467 ± 317 (11) | +520 ± 235 (12) | −219 ± 2 (0) |
| s18 (486 k) | 0.52 / 12.2 | +394 ± 684 (10) | +1293 ± 1257 (9) | +1626 ± 426 (15) | +72 ± 78 (12) | −51 ± 2 (0) |
| s21 (567 k) | 0.04 / 15.2 | −1787 ± 476 (2) | −413 ± 1179 (8) | +1108 ± 512 (14) | −11 ± 53 (8) | −34 ± 1 (0) |

Reading: drive PG does not precede the collapse (noise at s14-s16, +2 se at s17): it is not the onset, only the
late holder at s21. The only downward term before the collapse is the fire PG itself through the cell at s14-s15
(−1.7 / −2.5 se), when D reaches 900 (404 k); from s16 on it pushes up (+3.8 se at s18). Head-level push on the fire
bias was positive at s14 (cut 1): the down push travels through the cell Jacobians, consistent with the common-offset
signature (fire samples of bad states leaking onto aligned states). Moderate evidence (one save at −2.5 se). Next
evaluator: split the fire PG by state bucket (angle × distance) at s14-s15 — prediction if true: far / off-axis
buckets carry the negative projection, close aligned positive.

## Cut 3c — fire PG split by state bucket, s14 / s15 (2026-11-28 20:40)

The developer's hypothesis (2026-11-28): far shots, missing more on average, pull the trigger down. Decision rule written
before: confirmed if the negative projection comes from ≥ 100 m buckets and aligned < 100 m pushes up; refuted if it
comes from close shots or is unrelated to distance. Fresh episodes (3 per save); buckets sum to `pg_fire` (max diff 4e-4).

| bucket (angle, m) — $\bar z$ aligned, mean ± se, t | s14 | s15 |
|---|---|---|
| aligned 0-100 | +352 ± 272 (+1.3) | +89 ± 124 (+0.7) |
| aligned 100-200 | +71 ± 153 (+0.5) | +188 ± 101 (+1.9) |
| aligned ≥ 200 | −227 ± 314 (−0.7) | −491 ± 244 (−2.0) |
| off-axis 0-100 | +242 ± 190 (+1.3) | −222 ± 235 (−0.9) |
| off-axis 100-200 | +133 ± 156 (+0.9) | −100 ± 121 (−0.8) |
| off-axis ≥ 200 | −660 ± 399 (−1.7) | +8 ± 170 (0.0) |
| total fire PG | −90 ± 555 | −528 ± 452 |

Verdict: **undecided**. Direction as predicted (only ≥ 200 m buckets negative, close / mid aligned positive) but no
bucket beyond 2 se; the total fire-PG down push of cut 3b (−801 / −1048) is not reproduced at s14 (−90 ± 555) with
new episodes, so the onset evidence is weaker than stated in 3b. Needed: ≈ 3× the rollouts (9 episodes per save,
≈ 20 min each) for a 3 se reading.

## Cut 3d — fire PG by bucket, 9 more episodes (pooled 72 rollouts per save, 2026-11-28 21:30)

Pooled = 3-episode + 9-episode runs (each run projects on its own $\nabla\bar z$; same checkpoint). $\bar z$ aligned.

| (mean ± se, t) | s14 | s15 |
|---|---|---|
| fire PG, cells < 100 m | **+487 ± 160 (+3.0)** | +145 ± 108 (+1.3) |
| fire PG, cells ≥ 100 m | **−705 ± 222 (−3.2)** | **−486 ± 161 (−3.0)** |
| fire PG, cells ≥ 200 m | **−714 ± 190 (−3.8)** | **−518 ± 121 (−4.3)** |
| aligned 0-100 | +412 ± 123 (+3.4) | +167 ± 55 (+3.0) |
| off-axis ≥ 200 | −695 ± 142 (−4.9) | −286 ± 90 (−3.2) |
| fire PG total | −217 ± 251 (−0.9) | −341 ± 207 (−1.6) |
| drive PG | +2427 ± 1007 (+2.4) | −2750 ± 1057 (−2.6) |

Verdict on the developer's hypothesis (rule of 3c): **confirmed** — through the liquid cell, fire samples of states with
the best target ≥ 200 m pull the aligned fire logit down (−3.8 / −4.3 se), close aligned ones pull it up (+3.4 /
+3.0 se). Not established: that this is the net driver — the fire PG total is not significant (far and near cancel)
and at s15 the drive PG pushes down too (−2.6 se, larger magnitude). Open cause of the leak: the cell reads the main
view only through $s=(\bar x,\bar y,\tanh(\max\ell/4))$, which carries no explicit range; untested.

## Cut 4 — counterfactual dense impact reward (2026-11-28 22:21)

The developer's proposal (2026-11-28): a dense reward at every shell impact, computed against the target. Fast evaluator:
same probe, same rollouts, advantages recomputed with $r + c\,e^{-d/10\,\mathrm{m}}$ per landed shell ($d$ = shell to the
target tracked at fire, `sum_miss_distance`), scaled by the run's return-scaler factor, critic unchanged; $c \in
\{0, 0.1, 0.3, 1\}$ (hit reward today: 3 × damage fraction). Control $c=0$ ≡ reference (exact). 4 episodes = 24 rollouts
per save; paired Δ = variant − reference per rollout. New target $\bar z$ off-axis ≥ 200 m (spraying risk).
Rule written before: solves if far ≥ 200 m push becomes ≥ 0 and total fire PG > 0 at ≥ 2 se; risk if $\bar z$ off-axis
far rises.

| fire PG on $\bar z$ aligned (mean ± se, t) | s14 | s15 |
|---|---|---|
| total, c = 0 | −707 ± 475 (−1.5) | −405 ± 325 (−1.2) |
| total, c = 1 | +581 ± 533 (+1.1) | +588 ± 467 (+1.3) |
| paired Δ total, c = 0.1 / 0.3 / 1 | +230 (+3.7) / +599 (+4.1) / +1288 (+4.6) | +173 (+2.8) / +460 (+2.8) / +993 (+2.9) |
| far ≥ 200 m, c = 1 | −221 ± 376 (−0.6) | +461 ± 264 (+1.7) |
| paired Δ far ≥ 200 m, c = 1 | +288 (+1.3) | +537 (+3.5) |
| **paired Δ total on $\bar z$ off-axis ≥ 200 m, c = 1** | **+1206 (+4.9)** | **+846 (+2.9)** |

Verdict: **does not solve it alone**. The dense reward lifts the trigger significantly and monotonically in $c$
(paired +2.8 to +4.6 se), but (1) at c = 1 the total is still not > 0 at 2 se and the far push at s14 does not
flip; (2) it lifts the off-axis far trigger by the same amount as the aligned one (+1206 vs +1288 at s14): the cell
moves one common offset, so the remedy restores the level, not the selectivity — first-order risk of spraying far
off-axis (hit 0.02) and emptying the reserve, the failure the 2026-11-06 removal and the dump history record.
Limits: first-order on the current policy and critic, side 1000, one $\sigma$ = 10 m.

## Cut 5 — range aliasing in the cell? (2026-11-28 23:05)

Hypothesis: the cell reads the view only through $s$ (3 values), so $h_{far}\approx h_{near}$ and far-miss fire credit
leaks onto close aligned states. Rule written before: true if 5-fold grouped linear AUC of « best target ≥ 200 m vs
< 100 m » on aligned (< 5°) rows is ≲ 0.65 from $h$ and ≳ 0.85 from the mask logits. Probe side 1000, 4 episodes,
`--features --aim_mask`, script `rl-hypothesis/scripts/range_aliasing.py`, raw data `outputs/train_558_ppo_liquid/probes/range/`.

| AUC far vs near, aligned (armed) | h (cell) | s (spatial softmax) | mask logits | mask mass | h, shuffled labels |
|---|---|---|---|---|---|
| s14 (far 19100 / near 3141) | 0.937 (0.946) | 0.883 (0.894) | 0.953 (0.957) | 0.881 | 0.504 |
| s21 (far 40171 / near 3790) | 0.895 (0.897) | 0.785 (0.787) | 0.940 (0.952) | 0.792 | 0.489 |

Verdict: **refuted**. The cell separates far from near linearly (0.94 / 0.90); $s$ alone carries range ($\tanh(\max\ell/4)$
tracks apparent size). Distinct representations do not exclude shared Jacobians, but « the cell lacks range » is out.

## Cut 6 — same far-shot leak in twin 557? (2026-11-28 23:57)

`arenai_agent_trigger_gradients` ported to 557's code (`617269ca` + probe file, aim-mask lines removed; worktree
`../arenai_wt_557`), 12 episodes = 72 rollouts per save, side 1000, $\bar z$ aligned. Rule written before: piste 1 true if
557 shows no significant ≥ 200 m down push at s14 / s15.

| (mean ± se, t) | 557 s14 | 557 s15 | 558 s14 (3d) | 558 s15 (3d) |
|---|---|---|---|---|
| fire PG, cells < 100 m | +63 ± 31 (+2.0) | +95 ± 44 (+2.2) | +487 ± 160 (+3.0) | +145 ± 108 (+1.3) |
| fire PG, cells ≥ 200 m | −126 ± 38 (−3.3) | −20 ± 28 (−0.7) | −714 ± 190 (−3.8) | −518 ± 121 (−4.3) |
| fire PG total | −88 ± 57 (−1.5) | +73 ± 50 (+1.5) | −217 ± 251 (−0.9) | −341 ± 207 (−1.6) |
| drive PG | +85 ± 165 (+0.5) | +64 ± 115 (+0.6) | +2427 ± 1007 (+2.4) | −2750 ± 1057 (−2.6) |
| RMS per rollout drive / fire | 2.8 | 2.3 | 4.5 | 5.3 |

Verdict: **refuted** — 557 has the same far-shot leak at s14 (−3.3 se, far/near ratio ≈ −2 vs −1.5 in 558); it fades at
s15 and the total turns positive, where 558's stays down. Absolute values are not comparable across runs (Adam
preconditioner, gradient scale); within-run ratios are. Distinctive 558 feature at equal index: the drive PG through
the cell has ≈ 2× the per-rollout RMS of the fire PG relative to 557 (4.5 / 5.3 vs 2.8 / 2.3; a first ratio of means,
≈ 10×, was inflated by a fire mean near 0 — corrected in cut 7) with a sign that swings (±2.5 se), null in 557 —
points to piste 2 (drive interference through the shared cell), tested in cut 7.

## Cut 7 — piste 2 timeline: drive vs fire PG through the cell, 557 vs 558 (2026-11-29 02:00)

Same ported probe on 557 s11 / s16 / s17 / s21 (3 episodes, 18 rollouts; s14 / s15 from cut 6), 558 from cuts 3b / 3c /
3d. Measure: per-rollout RMS ratio of the drive and fire PG projections on $\bar z$ aligned (scale-free within a run).
Rule written before: piste 2 true if 558's ratio rises above 557's before / during s15-s17 and the drive push is
downward there.

| save | 557 RMS drive/fire | 557 drive PG (t) | 558 RMS drive/fire | 558 drive PG (t) |
|---|---|---|---|---|
| s11 | 3.2 | +1.0 | — | — |
| s14 | 2.8 | +0.5 | 2.3-4.5 | +1.1 to +2.1 |
| s15 | 2.3 | +0.6 | 3.8-5.3 | −1.0 to −2.7 |
| s16 | 2.8 | −2.0 | 3.4 | +0.2 |
| s17 | 1.5 | −0.7 | 12.7 | +2.0 |
| s18 | — | — | 1.2 | +0.6 |
| s21 | 1.8 | +0.8 | 1.1 | −3.8 |

Verdict: **undecided, weak**. 558's drive share is ≈ 1.5-2× 557's at s14-s16 and ×8 at s17 (collapse window,
CSV fire 1.4 → 0.1 at 432-459 k), then below 557 at s18 / s21. But its sign swings (up at s14 / s17, down at s15 /
s21): a growing random-sign push, not a directional cause of the drop. First-order projections per save cannot settle
it; the causal test is a counterfactual replay (K Adam steps from s14 with / without the drive term in the cell).

## Cut 8 — drive σ: throttle collapse in 558 (2026-11-29 01:44)

Probe CSV now exports `drive_sigma_dir_x/y` (appended columns); 2 episodes, side 1000, stochastic, each save.
$H_y$ = tanh-Gaussian entropy estimate of `dir_y` (joystick y), target −1 (automatic α per action).

| save | 557 σ dir_x / dir_y (p50) | 557 μ dir_y p50, $H_y$ | 558 σ dir_x / dir_y (p50) | 558 μ dir_y p50, $H_y$ |
|---|---|---|---|---|
| s11 | 0.149 / 0.168 | −0.02, −0.32 | 0.366 / 0.094 | −0.05, −0.98 |
| s14 | 0.137 / 0.267 | +0.08, +0.08 | 0.386 / 0.048 | −0.02, −1.60 |
| s15 | 0.136 / 0.259 | +0.17, +0.04 | 0.407 / 0.034 | −0.01, −1.96 |
| s17 | 0.158 / 0.250 | +0.17, 0.00 | 0.433 / 0.025 | 0.00, −2.27 |
| s21 | 0.183 / 0.198 | +0.40, −0.31 | 0.279 / 0.026 | −0.04, −2.19 |

CSV: 558 `alpha_dir_y` 0.0001 (250 k) → 0.0003 (405 k) → 0.0008 (486 k) → 0.0018 (567 k), every other α ≈ 0.0001;
557 `alpha_dir_y` 0.0001 throughout. Verdict: **established** — 558's throttle collapses to a deterministic zero
($\mu_y\approx0$, $\sigma_y$ 0.094 → 0.025, $H_y$ below its target from s14) while 557 drives forward ($\mu_y$ +0.17 to +0.40);
the α regulator rises ×18 but does not hold the target. Consequences: (1) $\nabla_\mu\log\pi_y\propto 1/\sigma_y$ grows ≈ 4×
s11 → s17, consistent with cut 7's growing drive variance; (2) a tank that does not move does not approach — the
game funnel failure. Cause of the throttle collapse open.

## Cut 9 — counterfactual replay s16 → s17, drive gradient cut from the trunk (2026-11-29 02:36)

`arenai_agent_drive_cut_replay`: two copies of s16 (+ its Adam state) replay the actor update (clipped surrogate,
α·H with the save's α, aim-mask BCE, KL stop 1.5 × 0.05, grad clip 0.5, 4 epochs, batches of 2400 rows) on 90
rollouts played by s16 (15 episodes, side 1000 ≈ the s16 → s17 interval); old log-probs re-anchored on each copy per
rollout, critic fixed. Copy B subtracts the drive outputs' vector-Jacobian product from every non-head parameter
(≡ $h$ detached for the drive head). Indicators measured on each rollout before training on it. Known answer: rollout
1 identical in both copies. Rule written before: confirmed if A drops and B holds; refuted if both drop alike;
undecided if A does not drop. Real reference (probe, 2 episodes): $p_{al}$ 0.073 → 0.012, close 0.56 → 0.07 at s16 → s17.

| rollouts | A full $p_{al}$ / close | B drive cut $p_{al}$ / close | A / B $p_{off}$ | A / B σ dir_y | A / B Adam steps per rollout |
|---|---|---|---|---|---|
| 0-10 | 0.085 / 0.78 | 0.082 / 0.77 | 0.009 / 0.008 | 0.047 / 0.044 | 12.4 / 12.7 |
| 10-30 | 0.073 / 0.65 | 0.070 / 0.64 | 0.008 / 0.007 | 0.086 / 0.122 | 6.3 / 8.1 |
| 30-60 | 0.102 / 0.65 | 0.091 / 0.63 | 0.014 / 0.010 | 0.059 / 0.130 | 1.6 / 4.7 |
| 60-90 | 0.193 / 0.76 | 0.079 / 0.67 | 0.060 / 0.006 | 0.020 / 0.106 | 1.0 / 4.6 |

Verdict: **undecided** — the replay does not reproduce the collapse: A's trigger rises (0.085 → 0.193) and sprays
off-axis (×6), with the KL stop cutting it to 1 step per rollout, instead of falling ÷6 as the real run. Updating on
rollouts of a fixed s16 behaviour policy is not the real on-policy dynamics, so piste 2 is not decided by this
instrument. Side observation: with the drive gradient out of the trunk, σ dir_y recovers (0.044 → 0.11-0.13) while A
collapses it again (0.020) — the throttle collapse goes through the trunk.

## Cut 10 — update starvation by the KL stop? (2026-11-29 18:00)

Hypothesis: the collapsed throttle σ inflates the KL, the KL stop cuts the actor epochs and the positive fire PG
(s16+) cannot reopen the trigger. Rule written before: true if `skip` rises to ≫ 0.1 at 430-460 k and stays there.
CSV, 54 k windows: 558 `skip` 0.065 / 0.079 / 0.078 / 0.037 at 378 / 432 / 486 / 540 k, `kl` 0.015 → 0.011
(557: skip 0.02-0.03, kl 0.015-0.021). Verdict: **refuted** — ≥ 90 % of the planned actor steps are taken through the
collapse. (The 1 step per rollout of cut 9 is an artefact of that off-policy replay.)

## Cut 11 — is the closed trigger the lineage's regime at D ≥ 900? 557 s21 probe (2026-11-29 18:09)

557 s21 (567 k, D 1000), binary `../arenai_wt_557` (no inference diff), sides 550 / 1000, 4 episodes, stochastic,
GPU shared with a running training. Rule written before: lineage regime if 557 s21 p_al ≈ 0.2.

| side 1000, aligned < 5° armed, by best-target distance: p_fire (n), hit/shell | 557 s14 | 557 s21 | 558 s14 | 558 s21 | 559 s21 |
|---|---|---|---|---|---|
| < 40 m | 0.84 (329), 0.93 | **0.92** (219), 0.89 | 0.56 (140), 0.74 | 0.18 (545), 0.91 | 0.25 (355), 0.82 |
| 40-100 m | 0.62 (1251), 0.57 | **0.85** (1343), 0.59 | 0.70 (1440), 0.44 | 0.25 (1968), 0.38 | 0.41 (2214), 0.47 |
| 100-200 m | 0.14 (1397), 0.17 | **0.45** (971), 0.27 | 0.43 (1985), 0.28 | 0.10 (4255), 0.16 | 0.25 (4810), 0.25 |
| 200-400 m | 0.07 (2928), 0.08 | **0.15** (1517), 0.07 | 0.06 (3603), 0.19 | 0.03 (9851), 0.10 | 0.07 (7027), 0.15 |

557 summary s21 (550 / 1000): p_al 0.926 / 0.916, p_off 0.075 / 0.047, det aligned —, hit/shell 0.256 / 0.193,
turret < 5° 0.153 / 0.131, 1st empty reserve 8.8 / 10.2 s, shots/tank/s 1.04 / 0.62. Verdict: **refuted** — 557's
trigger opens further s14 → s21 at every distance while 558 / 559 close: the collapse is specific to the aim-mask
lineage (558, 559), with the same far-shot leak present in both lineages at s14 (cut 6). Not a common offset: 558
loses ≈ 2.5 logits below 100 m and ≈ 0.8 beyond 200 m.

## Cut 12 — what the trigger reads inside aligned close states (2026-11-29 18:20)

Armed rows, target < 5° and < 100 m, side 1000 (`scratchpad` scripts, existing probe CSVs).

- In every checkpoint the fire logit is one readout of a cell « lock » state shared with the canon σ and the zoom:
  rank correlation logit ↔ σ_canon_x / σ_canon_y / p_zoom = −0.97 / −0.94 / +0.85 (558 s14), −0.97 / −0.98 / +0.85
  (558 s21), −0.98 / −0.96 / +0.88 (559 s21), −0.79 / −0.87 / +0.57 (557 s21).
- Share of these rows locked (p_fire > 0.5): 557 s14 0.74, 557 s21 0.92, 558 s14 0.82, 558 s21 0.19, 559 s21 0.38.
- 558 s21 p_fire by steps since the tank's (re)spawn: 0.40-0.44 (< 50) → 0.30 (50-100) → 0.17 (≥ 100); 557 s21 flat
  0.87 → 0.79; 558 s14 0.70 → 0.51 (≥ 400). By consecutive aligned steps (1-2 / 3-4 / 5-8 / 9-16 / > 16): 558 s21
  0.15 / 0.22 / 0.26 / 0.35 / 0.40, 558 s14 0.36 / 0.63 / 0.71 / 0.78 / 0.81, 557 s21 0.64 / 0.86 / 0.89 / 0.90 /
  0.92; 42 % of 558 s21's rows are at 1-2 steps (558 s14 20 %, 557 s21 17 %).
- Not explained by the reserve level, the angle within 5°, the critic value (flat tables).

## Cut 13 — did the cell lose the alignment information? (2026-11-29 18:35)

`range/` exports (h, s, mask logits), 5-fold grouped linear AUC, armed rows < 100 m. Rule written before: information
loss if « aligned < 5° vs 10-30° » from h falls toward 0.5 at s21.

| | s14: aligned vs off | s14: locked vs not (aligned) | s21: aligned vs off | s21: locked vs not (aligned) |
|---|---|---|---|---|
| s (spatial softmax) | 0.859 | 0.790 | 0.808 | 0.653 |
| mask logits | 0.968 | 0.775 | 0.983 | 0.642 |
| h (cell output) | 0.952 | 0.998 | 0.928 | 0.995 |

Verdict: **refuted** — h still separates aligned from off-axis at s21 (0.93) and the mask is sharper (0.98); the lock
no longer follows it (s → lock 0.79 → 0.65; p_fire by centroid radius < 0.05 / 0.1-0.2 / 0.2-0.4: s14 0.77 / 0.70 /
0.49, s21 0.07 / 0.21 / 0.20). The collapse is not a loss of perception or representation: it is where the policy
placed the lock. Open lead (untested): the lock decays with the tank's age in 558 s21 only — recurrent state of the
cell; evaluator = reset of the actor hidden state every N steps at inference.

## Cut 14 — policy change or situation change? Shadow checkpoint (2026-11-29 20:45)

`arenai_agent_probe --shadow_save` (new): a second checkpoint reads the same observations, with its own hidden
state, and never acts. Side 1000, 3 episodes, stochastic. Raw data `outputs/train_558_ppo_liquid/probes/shadow/`.
Rule written before: pure policy change if the shadow reproduces its own-trajectory level; pure situation change if
acting and shadow agree.

| p_fire, armed, target < 5° (n) | s14 acts: s14 / shadow s21 | s21 acts: s21 / shadow s14 |
|---|---|---|
| < 40 m | 0.59 / 0.31 (96) | 0.23 / 0.40 (210) |
| 40-100 m | 0.71 / 0.34 (1369) | 0.19 / 0.37 (1633) |
| 100-200 m | 0.39 / 0.17 (1614) | 0.09 / 0.24 (3048) |
| 200-400 m | 0.11 / 0.03 (3055) | 0.04 / 0.12 (7965) |
| off-axis ≥ 20° | 0.015 / 0.002 | 0.001 / 0.014 |
| locked share (p > 0.5), < 100 m | 0.86 / 0.28 | 0.14 / 0.35 |

Verdict: **both, about half each**. On identical observations s21 fires ≈ 0.5× s14 (policy); and s14's own policy
fires ≈ 0.5× as much on s21's aligned states as on its own (0.71 → 0.37 at 40-100 m): the aligned-close states met
at s21 are different states. The 0.70 → 0.19 drop of `save_21.md` is the product. p_al across checkpoints is
population-confounded; hybrids of cuts 1-2 too. Limit: the shadow's hidden state runs on a trajectory it did not
drive.

## Cut 15 — what changed in the close-range situations: the turret no longer settles (2026-11-29 20:46)

Existing side-1000 probes. « Close enemy » = nearest enemy < 100 m; yaw = its bearing from the gun.

| | 557 s14 | 557 s21 | 558 s14 | 558 s21 | 559 s21 |
|---|---|---|---|---|---|
| share of rows with a close enemy | 0.22 | 0.24 | 0.18 | 0.35 | 0.30 |
| gun within 5° of it (yaw) | 0.12 | **0.20** | 0.16 | 0.086 | 0.125 |
| aligned close rows: turret rate p50 (°/step) | 1.59 | 1.05 | **0.77** | 1.30 | 1.36 |
| aligned close rows: σ canon x p50 | 0.021 | **0.016** | 0.022 | 0.065 | 0.069 |
| aligned close rows at 1-2 consecutive aligned steps | 0.28 | 0.17 | 0.20 | 0.42 | 0.31 |
| p_fire, aligned close, turret rate < 0.5 / ≥ 4 °/step | 0.83 / 0.32 | 0.92 / 0.51 | 0.78 / 0.11 | 0.34 / 0.03 | 0.53 / 0.09 |

Established: between s14 and s21 the aim-mask lineage stops holding the gun on close enemies (present 2× as often,
gun on them half as often, passes 1.7× faster with σ canon ×3) while 557 holds more (0.12 → 0.20). The fire logit is
a readout of that hold (cut 12): the symptom is the close-range engagement (hold + trigger, one cell state), not
the trigger head. `turret < 5°` rising in `save_21.md` is far targets (aligned ≥ 200 m rows 14.7 k → 35.2 k).

## Cut 16 — what the trunk reads of the view in 558 / 559 (code `5f3a41fe` + `range/` exports, 2026-11-29 20:46)

Structural (code): the trunk's only view input is $s=(\bar x,\bar y,\tanh(\max\ell/4))$, $\bar x=\sum_c
\mathrm{softmax}(\ell)_c\,x_c$ over all 128 cells, temperature 1; plus 64 detached panorama probabilities and the
sensors (velocities, orientations, item poses, health, hit direction, shells, cooldown — no position). Nothing of the
terrain, the obstacles or the arena limits reaches the trunk, and leaving the arena is a death
(`jolt_enemy_tank.cpp`). 557's trunk read the flattened 7-block CNN.

Measured (enemy rows, 20 k sample; true position = centroid of the label cells):

| nearest enemy in field | softmax mass on label cells p50 (s14 / s21) | gain $\partial\bar x/\partial x_{true}$, R² (s14) | (s21) |
|---|---|---|---|
| < 100 m, 1 blob | 0.70 / 0.76 | 0.54, 0.60 | 0.64, 0.68 |
| 100-200 m, 1 blob | 0.33 / 0.67 | 0.34, 0.39 | 0.53, 0.56 |
| ≥ 200 m, 1 blob | 0.08 / 0.15 | 0.19, 0.21 | 0.26, 0.26 |
| < 100 m, ≥ 2 blobs | 0.77 / 0.81 | 0.60, 0.40 | 0.58, 0.36 |

Views with ≥ 2 enemy blobs: 0.32 / 0.40 of enemy rows; empty views: centroid within 0.2 of the centre in 0.18 of rows
(told apart by $m$ only). The centroid is a confidence-shrunk, multi-target-averaged position whose gain drifts with
distance and training (0.19 → 0.64).

Link to the symptom **not established**: inside aligned close rows the closed trigger is not concentrated on
ambiguous views (1 blob / ≥ 2 blobs 0.18 / 0.22 at s21, 0.66 / 0.70 at s14; mass on target > 0.85: 0.25 at s21).

## State (2026-11-29 20:47)

Real problem as measured: in the aim-mask lineage the close-range engagement (gun hold + trigger) is unlearned
between 380 k and 570 k while the gun settles on far targets; half of the p_al drop is that, half a lower trigger
at equal observation. Cause open. Ruled out today: KL-stop starvation, lineage regime, information loss in the cell,
view ambiguity as the place of the closure. Developer (2026-11-29): the hidden-state reset proposed after cut 13 is
a patch, not to be run; name the problem before any solution.

## Cut 17 — per-step credit for laying the gun on a close enemy (2026-11-29 20:55)

`rl-hypothesis/scripts/aim_hold_credit.py`: offline GAE (probe critic value, rewards scaled by the checkpoint's
return scaler, emptied-reserve penalty restored), normalised; per close-enemy row (< 100 m)
$\hat A\,\varepsilon\,d$ (toward: policy gradient on μ in σ units, projected on the direction $d$ that lowers the
bearing error) and $\hat A(\varepsilon^2-1)$ (gradient on log σ), se clustered by tank-episode; null = ε permuted.
Rule written before: the lineages differ if 557 shows a positive toward / negative σ credit beyond 2 se where 558 does
not. Existing probes 557 s14 / s21, 558 s14 / s21, 559 s21 (sides 550, 1000) and 558 s13-s18 (side 1000).

Verdict: **within noise, instrument undecided**. Every toward and σ term is inside ± 2 se in 557 as in 558 / 559
(se 0.02-0.10; isolated ± 2-3 se cells do not repeat across sides or saves). The per-step credit of the gun gesture is
below this instrument's floor in both lineages — as recorded since 2026-11-18 (ρ ≈ 0.01-0.03) — so it does not
separate them; at an entropy coefficient of 1e-4 to 8e-4 the equilibrium terms are ≈ 1e-3, 50× under the floor.

## Cut 18 — the gun parks beside the close enemy; the trunk reads it (2026-11-29 21:00)

`rl-hypothesis/scripts/gun_offset_timeline.py`. Parked = nearest enemy < 100 m, within 40° of the gun, its bearing
stable (|Δyaw| < 1°/step). Signed bearing of the enemy from the gun, quartiles; side 1000 (side 550 agrees).

| | 557 s14 | 557 s21 | 558 s14 | 558 s21 | 559 s13 | 559 s21 |
|---|---|---|---|---|---|---|
| bearing p25 / p50 / p75 (°) | −0.9 / +0.8 / +3.0 | **−0.6 / +0.6 / +1.7** | −6.8 / −1.8 / +0.3 | −14.6 / −8.0 / −4.2 | −1.7 / +1.2 / +6.6 | +0.5 / +3.5 / +10.7 |
| share within 2.5° | 0.60 | **0.75** | 0.44 | 0.10 | 0.39 | 0.29 |
| p_fire parked | 0.81 | **0.90** | 0.64 | 0.22 | 0.45 | 0.35 |

`range/` exports, 558 parked rows: s14 true target centroid x +0.06, trunk input $\bar x$ +0.06; s21 true +0.25,
$\bar x$ +0.23 (softmax mass on target 0.82). Established: at s21 the policy holds the gun ≈ 8° beside close enemies
(558) or ≈ 3.5-5° on the other side (559) while its input reports the offset correctly — a choice of the policy, not
a perception error; the aim-mask lineage is looser than 557 from s12-s14 on.

## Cut 19 — chronology s12 → s21: the gun hold breaks before the trigger closes (2026-11-29 21:12)

558, side 1000, 3 episodes per save (`probes/offset_timeline/`), same binary.

| save (index, D) | parked within 2.5° | gun < 5° of a close enemy | σ canon x on target | p_fire parked | p_fire on target (< 2.5°) |
|---|---|---|---|---|---|
| s12 (324 k, 737) | 0.38 | 0.189 | 0.025 | 0.75 | 0.71 |
| s13 (351 k, 793) | 0.43 | 0.169 | 0.027 | 0.56 | 0.56 |
| s14 (378 k, 823) | 0.44 | 0.160 | 0.022 | 0.64 | 0.63 |
| s15 (405 k, 853) | 0.47 | 0.133 | 0.020 | 0.64 | 0.62 |
| s16 (432 k, 900) | 0.27 | 0.070 | 0.052 | 0.70 | 0.40 |
| s17 (459 k, 900) | 0.07 | 0.028 | 0.183 | 0.15 | 0.05 |
| s18 (486 k, 900) | 0.12 | 0.074 | 0.208 | 0.22 | 0.13 |
| s19 (513 k, 900) | 0.19 | 0.046 | 0.246 | 0.31 | 0.14 |
| s21 (567 k, 900) | 0.10 | 0.086 | 0.092 | 0.22 | 0.16 |

Established (one seed, 27 k resolution): s12-s15 stable; at s16, the first save at D 900, the gun hold halves
(within 2.5° 0.47 → 0.27, gun on a close enemy 0.133 → 0.070, σ canon ×2.6) while the trigger of a parked gun is
unchanged (0.64 → 0.70); at s17 σ canon is ×9 and the trigger closes. The gun hold breaks first, the trigger follows.
CSV lead, not a cause: `alpha_canon_y` 5e-4 → 8e-4 (s11 → s17) and `alpha_dir_y` 1e-4 → 5e-4 in 558, both ≥ 7e-4
from s11 in 559, ≤ 2e-4 and falling in 557; `Hc` jumps −0.92 → −0.55 at s18 (558) and −0.88 → −0.34 at s15 (559).

## State (2026-11-29 21:15)

Symptom restated: in the aim-mask lineage the canon policy lets go of close enemies when D reaches 900 (σ canon ×9,
gun parked beside the target), then the trigger closes. Open: what raises the canon σ / moves the parking point
at 405-459 k. The far-shot leak on the fire logit (cut 3d) is not the first event.

## Cut 20 — which force undoes the gun hold? Per-term gradient attribution on the canon (2026-11-29 21:30, rule)

Regression to explain (cut 19): hold acquired s12-s15, lost s16-s17. Named forces: **A** the policy gradient of
close-enemy rows stops paying the hold; **B** the policy gradient of mid / far rows moves the close-range canon
through the shared weights; **C** the entropy bonus raises σ.
Instrument: `arenai_agent_trigger_gradients --scope actor` extended (canon PG per axis and per nearest-enemy
distance, entropy per axis; projected parameters = every actor parameter stepped by the run's Adam), targets
$\overline{\log\sigma_x}$ and $\overline{\log\sigma_y}$ on rows « nearest enemy < 100 m within 5° of the gun », and
`mu_toward` = mean canon_x μ toward a nearest enemy < 100 m at 2.5-20°. Adam-preconditioned projection, mean ± se
over rollouts. 558 and twin 557 (ported, `../arenai_wt_557`), s14-s17, 4 episodes = 24 rollouts each, side 1000.
Known answer (558 s14, 6 rollouts): `h_canon` raises both σ targets 6 / 6 (+54 ± 1); `mu_toward` mean +0.037.

Rule written before reading: **A** if `pg_canon_near_0_100` turns ≥ +2 se on log σ (or ≤ −2 se on `mu_toward`) at
s15-s16 after being negative at s14; **B** if `pg_canon_near_100_200` or `_200_inf` is ≥ +2 se on log σ (or ≤ −2 se
on `mu_toward`) at s15-s16 while the near term still holds, and 557 does not show it or its near term outweighs it;
**C** if `h_canon` + `h_drive` reach the size of the net `pg_canon` and grow s14 → s16; undecided if nothing passes
2 se.

### Cut 20 — result (2026-11-29 23:20)

Raw: `outputs/train_55{7,8}_ppo_liquid/probes/canon_gradients/save_1{4,5,6,7}.json`, read with
`rl-hypothesis/scripts/read_term_gradients.py`. Cost 26 min per save per run (4 episodes, `--scope actor`, cuda).
Target $\sum\log\sigma_x$ on on-target rows, Adam-preconditioned push, mean over 24 rollouts (t = mean / se, rollouts
> 0); > 0 = the term raises σ. Entropy terms carry their α. `log_sigma_y_on` reads the same.

| term | 558 s14 | 558 s15 | 558 s16 | 558 s17 | 557 s14 | 557 s15 | 557 s16 | 557 s17 |
|---|---|---|---|---|---|---|---|---|
| mean log σ_x on target | −3.46 | −3.47 | −3.50 | −2.00 | −3.42 | −3.00 | −2.96 | −3.02 |
| `h_canon` (entropy x + y) | +74 (24/24) | +59 | +67 | +165 | +11 (24/24) | +13 | +11 | +8 |
| `pg_canon` | −201 (−0.3) | −694 (−1.0) | +272 (+0.3) | −4048 (−2.5) | −636 (−0.7) | +603 (+0.5) | +1505 (+1.4) | −175 (−0.2) |
| `pg_canon_near_0_100` | −5 (−0.0) | −346 (−0.6) | +617 (+0.6) | −3958 (−3.0) | −621 (−0.7) | +1086 (+0.9) | +1907 (+2.0) | −219 (−0.2) |
| `pg_canon_near_100_200` | −360 (−1.0) | −213 (−0.6) | −384 (−1.2) | −65 (−0.1) | +57 (+0.3) | −386 (−1.3) | −389 (−1.3) | −72 (−0.2) |
| `pg_canon_near_200_inf` | +165 (+1.1) | −136 (−0.9) | +39 (+0.9) | −25 (−0.4) | −72 (−1.1) | −98 (−0.9) | −13 (−0.2) | +116 (+0.8) |
| `pg_drive` | −577 (−1.7) | −570 (−1.3) | **+1505 (+4.3, 18/24)** | −8040 (−2.0) | +44 (+0.3) | +56 (+0.2) | +174 (+0.7) | +147 (+0.6) |
| `pg_fire_off_200_inf` | **+290 (+4.7, 21/24)** | +133 (+2.3) | +18 (+0.3) | +193 (+2.7) | +7 (+0.2) | +19 (+0.3) | +115 (+1.9) | −1 (−0.0) |

`mu_toward` (558): `pg_drive` +25 (+0.7) / +20 (+0.4) / **−232 (−3.6)** / +263 (+2.2); `pg_fire_off_200_inf`
−37 (−4.5) / −19 (−2.1) / −2 / −14 (−2.4); `pg_canon_near_0_100` −0 / +40 / +10 / +470 (+2.5). 557: no term beyond
2.1 se.

Verdict by the rule: **undecided on A and B**. The canon head's own policy gradient is not resolved (|t| ≤ 1.2 at
s14-s16, per-rollout sd ≈ 3000-4500 against a standing entropy push of 60-80); the 557 control itself passes the A
threshold at s16 (+2.0 se) while holding its gun, so that threshold does not discriminate at 24 rollouts. B: the mid
/ far canon terms never raise σ beyond 1.1 se and are mostly negative. **C not met as written**: the entropy push
does not grow s14 → s16 (74 / 59 / 67); it grows ×2.5 only at s17, after the break (α unchanged, σ already up).

Established beside the rule:
- Entropy push on the on-target canon σ = 6-7× 557's from s14 on (24/24 rollouts both runs). Decomposition (CSV α):
  558 s14 α_canon_x 3.3e-4, α_canon_y 7.3e-4 (rising 5.7e-4 → 8.0e-4, s12 → s16); 557 1.7e-4, 1.4e-4 (falling to
  the 1e-4 floor at s17). Push / α: 558 ≈ 7e4 per axis, 557 ≈ 3-4e4. In 558 the pitch bonus is 2/3 of the push on
  the yaw σ (49 of 74).
- This probe's on-target mean log σ_x is flat s14-s16 (−3.46 / −3.47 / −3.50) and jumps at s17 (−2.00): the σ break
  sits between 432 k and 459 k; what moves at s16 is the share of rows on target (cut 19).
- At s17 the close-row canon PG pulls σ back down (−3.0 se) and pays the lay (+2.5 se): the restoring signal exists
  once σ is large.

Post hoc leads (outside the rule, to be replicated before any reading as a cause):
- **D — another head's policy gradient moves the canon through the shared weights.** `pg_drive` flips to raising
  the on-target canon σ at s16 (+1505, +4.3 se, 20× the entropy push) and lowering `mu_toward` (−3.6 se), after
  −577 / −570 at s14 / s15; 557 ≤ 0.7 se at every save. The sum of all terms on log σ_x changes sign at s16
  (≈ −560, −1200, +2000), carried by `pg_drive`. Prior: cut 9 (drive gradient cut from the trunk s16 → s17 did not
  reproduce the trigger collapse) and 559 (split cells, same collapse) — D through the cell alone is not
  sufficient; the aim-mask CNN (soft-argmax not detached) and the trunk stay shared in 559.
- Far off-axis fire credit (`pg_fire_off_200_inf`) raises the on-target canon σ at s14 / s15 / s17 (+4.7 / +2.3 /
  +2.7 se, 4× the entropy push at s14) and lowers `mu_toward` (−4.5 / −2.1 / −2.4 se); 557 ≤ 1.9 se.
Multiple comparisons: ≈ 23 terms × 2 independent targets × 8 saves; |t| > 4.3 expected ≈ 0.1 times by chance.

## Cut 21 — replication of lead D at 558 s16 (2026-11-29 23:25, rule)

Same probe, 558 s16, 8 episodes = 48 rollouts (`canon_gradients/save_16_rep.json`). Population: the rollouts that
differ from cut 20's 24 (all 48 if the probe is not deterministic, else the last 24). Rule written before reading:
**D replicated** if `pg_drive` ≥ +2 se on `log_sigma_x_on` and ≤ −2 se on `mu_toward`; **not replicated** if both
|t| < 1 or a sign reverses; else undecided.

### Cut 21 — result (2026-11-30 00:00)

39 min. The probe is not deterministic (per-rollout values differ from cut 20's from the first rollout): all 48
rollouts are independent of cut 20. Within-episode clustering absent (variance of episode means / expected ≈ 1), so
rollout-level se hold.

| 558 s16, push on $\sum\log\sigma_x$ on target | cut 20 (24 rollouts) | cut 21 (48 rollouts) |
|---|---|---|
| `pg_drive` | +1505 (+4.3, 18/24) | +33 (+0.1, 27/48) |
| `pg_canon` | +272 (+0.3) | −1191 (−2.3, 20/48; 0/8 episodes > 0) |
| `pg_canon_near_0_100` | +617 (+0.6) | −937 (−2.1) |
| `pg_fire_off_200_inf` | +18 (+0.3) | +18 (+0.6) |
| `h_canon` | +67 (24/24) | +66 (48/48) |

`mu_toward`: `pg_drive` −232 (−3.6) → +11 (+0.2); `pg_canon` +51 → +330 (+1.4).

Verdict by the rule: **D (drive head) not replicated** — cut 20's +4.3 se was a draw; a single |t| ≈ 4 on 24
rollouts of this instrument is not evidence. Far off-axis fire credit on the canon σ: absent at s16 in both samples
(+18), the save before the break; its s14 reading (+290, 4/4 episodes) has one independent episode (+4, 6 rollouts):
unreplicated.
Established at s16 (independent sample): no measured term raises the on-target canon σ except the entropy bonus
(+66 + 8), and the canon head's own PG pulls it down (−1191); the first-order sum of the measured terms predicts σ
shrinking, yet log σ_x goes −3.50 → −2.00 by s17. The force that breaks the hold is not among the terms measured
at the saved checkpoints. Not measured: (1) the supervised aim-mask loss — `(actor_loss + AIM_MASK_COEFFICIENT ·
aim_mask).backward()` with coefficient 1 steps the actor's vision CNN, whose soft-argmax is the trunk's view input;
absent in 557, absent from the attribution; (2) the 27 k steps between s16 and s17; (3) the training data
distribution (curriculum D 900, emptied-reserve penalty) vs the probe's (side 1000).

## Cut 22 — does the supervised aim-mask loss move the canon? (2026-11-30 00:00, rule)

Named force **E**: the descent of `AIM_MASK_COEFFICIENT · aim_mask_loss` (coefficient 1, same backward as the actor
loss) changes the vision CNN, hence the trunk's view input $s$, hence the canon σ and lay point on unchanged
situations. Specific to the aim-mask lineage (558, 559), absent in 557. Probe term `aim_mask` =
$-\,n_{valid}\cdot\mathrm{loss}$ per block, same per-row scale as the PG and entropy terms. 558 s15 and s16, 8
episodes = 48 rollouts each, `--scope actor`, side 1000 (`canon_gradients/save_1{5,6}_mask.json`).
Known answer: the term's gradient is zero outside the vision CNN and the mask head.
Rule written before reading (cut 21's lesson: one |t| ≈ 4 on 24 rollouts is not evidence — both halves required):
**E supported** if `aim_mask` is ≥ +2 se on `log_sigma_x_on` in each half of the 48 rollouts at s16 and the sum of
the base terms (PG and entropy of the four heads + `aim_mask`) is > 0; **E present but too small** if significant in
both halves with |mean| below the canon PG's pull of the same sample; **E refuted** if |t| < 1 on the 48 rollouts or
the sign is negative. `mu_toward` reported with the same halves.

### Cut 22 — not run (2026-11-30)

The probe term `aim_mask` was coded uncommitted and dropped before any run: the developer decided to remove the
aim-mask supervision from the four agents (plan `.claude/plans/2026-11-30_aim-potential-reward-no-mask.md`), « on
vire comme va plus y avoir de aim mask ». Force E stays unmeasured; the question lapses with the supervision.
