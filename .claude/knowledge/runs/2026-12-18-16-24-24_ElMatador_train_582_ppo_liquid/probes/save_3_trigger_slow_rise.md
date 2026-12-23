# train_582 — what lifts the trigger with guns born north

Run 582 (`869578f9`, guns north, sides 500–1000 drawn), probed 2026-12-23 14:32–18:59 with
`build/arenai_agent/arenai_agent_probe` (built 12-22 18:37), game's spawn (`--spawn built`), sampled, 32 tanks,
10 shells: save_3 (81 k) `save_3_side{550,1000}_built_2048ep` (2048 episodes per side, 112 and 128 min; 3.54 M
and 4.27 M live rows); save_0 and save_5 (135 k) `save_{0,5}_side550_built_64ep_feat` (64 episodes with the
cell's output, 3 min 07 each). `rl-hypothesis/scripts/fire_bias_gradient.py` (push $A\,(\text{fire} -
p_\text{fire})$ × 1000 per armed decision, se by tank life; 63 s and 80 s on the long exports) and
`fire_logit_parts.py`.

## Verdict

The slow rise of 582's trigger (armed fire probability 0.50 / 0.51 / 0.56 / 0.59 / 0.66 at saves 0 / 1 / 2 / 3 / 5)
has the cause of 588's fast one: the hit pay of the shots within 5° of the best target, taken by the fire head's
own weights. At 81 k the events' part of the push over all armed decisions is +2.95 ± 0.40 (side 550) and
+1.07 ± 0.30 (side 1000), the shots within 5° carrying +16.0 ± 1.2 and +3.8 ± 0.6 per decision; the aim help with
the cut payment (+0.12 ± 0.50 / +0.09 ± 0.54) and the critic (+0.05 ± 0.41 / −0.63 ± 0.39) do not push. Of the
mean armed logit's rise from save_0 to save_5, +0.665 (side 550), the head's weights carry +0.641, the bias
+0.025, the cell's output moved under the first head −0.001. « Hits at the random floor » still means 0.056 /
0.011 hit per shell within 5° at save_3 (all shells 0.022 / 0.004).

Rule written before the launch, per source: the rare hits (events' part positive, carried by the shots within
5°): met on both sides; the cut payment (aim help's part positive at every angle): not met; the critic (its part
positive): not met. Whole push over all armed decisions: +3.14 ± 0.50 (side 550), +0.50 ± 0.47 (side 1000, not
resolved, the critic's part subtracting). Known answers: fire probability 0.499 at save_0, logit rebuilt to
5.6e-7 / 6.0e-7.

## Push per armed decision × 1000, save_3 (81 k), `alpha_fire` 2.8e-4

| side | angle | n | whole | events' part | aim help's (cut included) | critic's | entropy bonus | share of the summed push |
|---|---|---|---|---|---|---|---|---|
| 550 | under 5° | 294 315 | +15.14 ± 1.35 | +15.96 ± 1.15 | −0.08 ± 0.97 | −0.67 ± 0.76 | −0.024 | +1.23 |
| 550 | 5–10° | 204 551 | −3.25 ± 1.30 | −5.47 ± 0.96 | +0.81 ± 1.20 | +1.18 ± 0.94 | −0.024 | −0.18 |
| 550 | 10–20° | 201 737 | −0.60 ± 1.07 | +0.35 ± 0.73 | −0.57 ± 1.18 | −0.41 ± 0.96 | −0.023 | −0.03 |
| 550 | 20° or more | 451 916 | −0.10 ± 0.55 | −0.56 ± 0.45 | +0.25 ± 0.79 | +0.21 ± 0.69 | −0.023 | −0.01 |
| 550 | all armed | 1 152 519 | +3.14 ± 0.50 | +2.95 ± 0.40 | +0.12 ± 0.50 | +0.05 ± 0.41 | −0.023 | 1 |
| 1000 | under 5° | 287 386 | +4.13 ± 1.06 | +3.75 ± 0.57 | +0.99 ± 1.07 | −0.59 ± 0.71 | −0.024 | +2.09 |
| 1000 | 5–10° | 193 082 | −1.00 ± 1.22 | −0.64 ± 0.57 | −0.64 ± 1.34 | +0.30 ± 0.92 | −0.024 | −0.34 |
| 1000 | 10–20° | 195 853 | −0.51 ± 1.15 | +0.49 ± 0.70 | −0.18 ± 1.32 | −0.82 ± 0.96 | −0.023 | −0.18 |
| 1000 | 20° or more | 448 232 | −0.73 ± 0.64 | +0.34 ± 0.53 | −0.06 ± 0.83 | −0.97 ± 0.65 | −0.023 | −0.57 |
| 1000 | all armed | 1 124 553 | +0.50 ± 0.47 | +1.07 ± 0.30 | +0.09 ± 0.54 | −0.63 ± 0.39 | −0.023 | 1 |

Hit per shell by angle at the shot, save_3 (under 5° / 5–10° / 10–20° / 20° or more): 0.056 / 0.002 / 0.0001 / 0
at side 550 (445 094 shells), 0.011 / 0.0001 / 0 / 0 at side 1000 (446 434 shells). At side 550 the shot 5–10° off
is pushed down by the events (−5.5 ± 1.0); the shot 20° or more off is neither paid nor charged, to ± 0.55.

## The 64-episode exports, side 550

| save | armed fire probability, on axis / 20° or more | push over all armed, whole | events' part | within 5°, events' part | \|w\| | common share of the cell's output | cosine on / off axis |
|---|---|---|---|---|---|---|---|
| 0 | 0.499 / 0.499 | −0.3 ± 2.3 | +1.05 ± 0.50 | +5.9 ± 1.6 | 0.010 | 0.49 | 0.994 |
| 5 (135 k) | 0.666 / 0.652 | +4.1 ± 2.7 | +2.7 ± 2.3 | +12.0 ± 6.6 | 0.161 | 0.57 | 0.979 |

Fire head over the run: bias 0 / +0.005 / +0.014 / +0.017 / +0.016 / +0.025 and \|w\| 0.010 / 0.058 / 0.090 /
0.105 / 0.124 / 0.161 at saves 0–5. Head's exact step at save_5, × 1000 on the off-axis mean logit: all armed
rows +170 ± 102, the rows within 5° +134 ± 74, the rows 20° or more off +46 ± 44.

## Not measured

589 (born at 0.12, 0.67 off axis by 81 k, no shot paid at save_3 on 32 episodes); why the cell's output is the
same on every armed decision at birth.
