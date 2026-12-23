# train_588 saves 2 and 5 — the turret head's own step, in view and off view, by the decisions that push

Run 588 (`d7bac787`), saves 2 (54 k) and 5 (135 k), read 2026-12-23 10:30 on the feature exports under the
training's spawn `save_{2,5}_side{550,1000}_laid_drawn_64ep_feat` (probe binary of `8676122c`, 32 tanks, 10 shells,
sampled, 64 episodes). `rl-hypothesis/scripts/turret_head_step.py <save>=<prefix> …`, 6 s per export. A replay on
the exported policy and critic: it bounds the head's step on these decisions, not what a training would do.

The turret-yaw mean is linear on the cell's output $h$ (128): $\mu = w \cdot h + b$ before tanh, the command
$\tanh(\mu + \sigma\varepsilon)$. At ratio 1 the surrogate's derivative on $\mu$ of decision $i$ is
$A_i \varepsilon_i / \sigma_i$; one plain-gradient step of the head moves $\mu_j$ by the mean over $i$ of
$A_i \varepsilon_i / \sigma_i \,(h_i \cdot h_j + 1)$. $s = -\operatorname{sign}(\text{yaw})$ is the command's sign
toward the nearest living enemy; near axis = gun's yaw under 5° off it, in view = 5–30°, off view = 30° or more.
Side gap of a bucket = the mean of $\mu$ over its decisions with $s = +1$ minus the mean over those with $s = -1$:
what the command follows of the enemy's side. Moves × 1000 per unit step, se clustered by tank life; pooled = mean
of the two sides, se in quadrature. Paying advantage = $s\varepsilon$ standardised, the known answer.

## Verdict

Not resolved at 64 episodes, in view or off view. The head's step under the trainer's advantage widens the
off-view side gap by +39 ± 64 at save_2 (side 550, the one export whose known answer holds off view) and
+155 ± 104 at save_5 (sides pooled): 2.6 % ± 4.3 % and 2.6 % ± 1.7 % of the paying advantage's step, at most
6.1 % at save_5 (+2 se). In view +52 ± 77 and +849 ± 406 (1.8 % ± 2.7 %, 2.4 % ± 1.1 %). No bucket of pushing
decisions moves either gap beyond 2 se at both saves, and no part of the advantage does. The per-decision
correlation off view (0.008–0.010, `save_5_turret_signal_apart.md`) predicts about 1 %: 2 se on it needs about
12 times the save_5 exports, 770 episodes per side.

Established beside it, on the paying advantage and the exported tensors:

- The off-view decisions' own pushes are not what moves the off-view gap, even paid: +258 ± 371 / +441 ± 166
  (save_2, sides 550 / 1000) and +234 ± 121 / +302 ± 756 (save_5), on 0.58–0.64 of the decisions, against
  +984 ± 129 / −258 ± 63 and +1021 ± 53 / +9769 ± 532 from the near-axis decisions. At save_5 the near-axis
  decisions carry 0.75 / 0.92 of the paid step on the off-view gap.
- Off view the two sides are close in the head's input and the command does not follow them: side gap of $h$
  0.17–0.38 off view against 1.13–3.05 near the axis (sides shuffled 0.03–0.04); side gap of $\mu$ −0.002 to
  −0.004 off view against +0.021 to +0.062 in view. From save_2 to save_5 the near-axis gap of $h$ grows
  (1.73 → 2.53, 1.13 → 3.05) and the off-view one does not (0.38 → 0.17, 0.37 → 0.38).

## Per export

| | save_2, 550 | save_2, 1000 | save_5, 550 | save_5, 1000 |
|---|---|---|---|---|
| decisions, in view / off view | 184 975, 36 582 / 107 195 | 152 721, 36 919 / 92 784 | 152 929, 17 191 / 97 351 | 184 235, 31 460 / 107 531 |
| side gap of $\mu$, in view / off view | +0.062 / −0.004 | +0.023 / −0.003 | +0.046 / −0.003 | +0.021 / −0.002 |
| side gap of $h$, near axis / in view / off view | 1.73 / 1.19 / 0.38 | 1.13 / 0.46 / 0.37 | 2.53 / 1.22 / 0.17 | 3.05 / 1.02 / 0.38 |
| cosine of the off-view gap of $h$ with the near-axis one | +0.44 | −0.49 | −0.01 | +0.80 |
| paying advantage, in-view gap | +5175 ± 937 | +496 ± 69 | +44 195 ± 4380 | +26 788 ± 2303 |
| paying advantage, off-view gap | +1483 ± 401 | +211 ± 206 | +1359 ± 138 | +10 578 ± 959 |
| … from near-axis / in-view / off-view decisions | +984 ± 129 / +241 ± 78 / +258 ± 371 | −258 ± 63 / +27 ± 90 / +441 ± 166 | +1021 ± 53 / +105 ± 36 / +234 ± 121 | +9769 ± 532 / +506 ± 159 / +302 ± 756 |
| as trained, in-view gap | +112 ± 152 | −9 ± 20 | +1018 ± 639 | +680 ± 501 |
| as trained, off-view gap | +39 ± 64 | −37 ± 77 | +47 ± 25 | +263 ± 206 |
| … from near-axis / in-view / off-view decisions | +27 ± 57 / +2 ± 12 / +11 ± 28 | −44 ± 71 / −21 ± 16 / +27 ± 27 | +44 ± 20 / +4 ± 5 / −2 ± 14 | +156 ± 180 / −39 ± 40 / +146 ± 80 |

Sides pooled, off-view gap, as trained by part of the advantage (save_2 / save_5): own and taken hits, kills,
death +10 ± 66 / +149 ± 142 (save_2 with the cell not read); aim help +4 ± 15 / −24 ± 28; critic −12 ± 39 / +25 ± 84. The entropy bonus's step:
+0.003 / +0.024.

## Known answers

- $\mu$ rebuilt from the export and the save's head: within 6.5e-7 of the exported one on the four exports. sd of
  $\varepsilon$ 0.997–1.002. Correlation of the noise toward the enemy with the yaw error's drop two decisions
  later +0.21 / +0.38 / +0.09 / +0.24.
- Trainer's advantage shuffled over the decisions, 20 draws per export: 0 to 2 beyond 2 se per gap, largest 2.47.
- Paying advantage beyond 2 se: met on seven cells of eight. Not met on the off-view gap of save_2 side 1000
  (+211 ± 206): its near-axis decisions push the gap the other way. That cell is not read.

## Rule, written 2026-12-23 before the reading, and what it met

Known answers on each export, stop if one is not met: $\mu$ rebuilt within 1e-4, sd of $\varepsilon$ in 0.95–1.05,
the noise toward the enemy correlating positively with the yaw error's drop; the paying advantage moving both
targets up beyond 2 se; at most 3 shuffled draws of 20 beyond 2 se per target. Reading, the trainer's advantage,
all decisions pushing, sides pooled, at both saves:

| move of the off-view target | stands |
|---|---|
| above +2 se at both saves | the head's step turns the gun toward an off-view enemy; the next link is what undoes it outside the head's step |
| under −2 se at both saves | the head's step turns it away |
| within 2 se, and the in-view target above it by more than 2 se of their difference | off view the step is weaker than in view |
| otherwise | not resolved at 64 episodes: the se is given as a share of the paying advantage's move |

A bucket of pushing decisions is the pusher of a target when its move is beyond 2 se at both saves. Predicted
before the reading: the whole step off view within noise.

The rule's first target was the mean of $s\mu$ over a bucket. It failed its known answer on save_5 side 1000: the
paying advantage moved the off-view target by −2257 ± 258, through the near-axis decisions (−2180 ± 120). With
more enemies on one side (mean $s$ −0.05 off view, +0.09 in view on that export) that mean moves with the part of
$h$ common to every decision. The side gap replaced it, the rule unchanged; the trainer's advantage had been read
on the first target, every all-decisions cell within 2.2 se. The fourth row applies.

## Not measured

- The head's step under the trainer's advantage at 2 se off view: about 770 episodes per side at save_5.
- Which part of $h$ the near-axis decisions' push reaches in the off-view decisions: the cosine of the two side
  gaps changes sign across the exports (−0.49 to +0.80).
- The game's spawn; the side gap of $h$ at save_0.
