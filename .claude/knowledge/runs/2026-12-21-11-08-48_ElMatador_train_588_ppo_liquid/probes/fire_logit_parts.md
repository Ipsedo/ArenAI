# train_588 — what the fire logit is made of at save_5, and what the fire head's own step separates

Run 588 (`d7bac787`), read 2026-12-23 09:30 on the feature exports under the game's spawn, sampled policy,
32 tanks, 10 shells: `save_{0,5}_side550_built_64ep_feat`, `save_{0,5}_side1000_built_16ep_feat` (cell output
$h$, 128, per decision), and on the `actor.pt` of saves 0–20.
`rl-hypothesis/scripts/fire_logit_parts.py <save>=<prefix> …`, 3 s. Known answer: the fire probability rebuilt
from the export and the save's head matches the exported one to 6e-7.

The fire head is linear on the cell's output: $z = w \cdot h + b$, $p_\text{fire} = \sigma(z)$. Armed decisions;
on axis = best target under 5°, off axis = 20° or more. Common part = $w \cdot \bar h$, $\bar h$ the mean of
$h$ over the armed decisions; own part = $w \cdot (h - \bar h)$.

## Verdict

The fire probability at every angle is the head's weights reading the part of the cell's output that is the
same on every armed decision. At save_5 that common part is +1.71 / +1.44 of the mean armed logit +1.81 / +1.53
(sides 550 / 1000), the bias +0.09, and the angle moves the logit by +0.35 / +0.29 on the axis and −0.37 / −0.15
off it. Every on-axis decision carries a positive weight toward the off-axis mean logit in the head's own
gradient step: a push on the on-axis decisions moves the off-axis logit by 0.79 / 0.96 of its on-axis move.
With `fire_push_by_source.md` (on the axis a push paid by the hits, off the axis none) and
`saves_2_5_trigger_gradients.md` (block move of the whole update, slope 0.92–1.02): the hits' push on the axis
lifts the trigger at every angle, and nothing pushes the off-axis logit back.

## The head taken apart, save_5, sides 550 / 1000

| head | p_fire on axis | p_fire off axis | off-axis decisions above 0.5 |
|---|---|---|---|
| as trained | 0.872 / 0.835 | 0.780 / 0.778 | 1.000 / 1.000 |
| bias removed | 0.863 / 0.823 | 0.766 / 0.763 | 1.000 / 1.000 |
| common part removed | 0.597 / 0.580 | 0.434 / 0.482 | 0.324 / 0.406 |
| own part removed | 0.859 / 0.822 | 0.859 / 0.822 | 1.000 / 1.000 |

Share of $|h|^2$ that is the common part: 0.32 at save_0, 0.45 / 0.48 at save_5. Cosine of the on-axis and
off-axis mean $h$: 0.99 at save_0, 0.84 / 0.93 at save_5. Weight of an on-axis decision toward the off-axis mean
logit, $h_i \cdot \bar h_\text{off} + 1$: 28.9 ± 6.3 sd (minimum 7.8) / 29.9 ± 7.7 (8.4) at save_5, 14.4 ± 3.2
(3.5) at save_0; positive on every on-axis decision.

Rise of the mean armed logit from save_0 to save_5, +1.81 / +1.53: bias +0.09, head weights on the common part
+1.71 / +1.43, cell output under save_0's head +0.01 (the head is born at $|w|$ 0.01).

## The head's weights over the run

| save | 0 | 1 | 2 | 3 | 5 | 8 | 11 | 14 | 17 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| bias | 0.000 | +0.054 | +0.069 | +0.076 | +0.090 | +0.129 | +0.149 | +0.167 | +0.167 | +0.174 |
| $\lvert w \rvert$ | 0.010 | 0.260 | 0.329 | 0.362 | 0.441 | 0.641 | 0.750 | 0.858 | 0.936 | 1.027 |

## Within noise

The head's exact plain-gradient step under the trainer's advantage on these exports (game's spawn): move × 1000
of the on-axis / off-axis mean logit from the on-axis decisions' pushes +86 ± 65 / +44 ± 54 (side 550, save_5),
+78 ± 103 / +78 ± 97 (side 1000); from the off-axis decisions' +4 ± 25 / +10 ± 32, +120 ± 83 / +135 ± 100. The
push itself is within noise on these exports (on axis +5.0 ± 3.8, side 550).

## Not measured

- The same reading under the training's spawn, where the on-axis push is established (no feature export).
- Saves 1 and 2, during the climb (no export).
- The cell and the encoders' share of the common part's growth: the gradient probe at `--scope cell`.
