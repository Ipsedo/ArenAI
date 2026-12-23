# Idea round on the trigger (2026-12-23)

The developer asked for ideas on the emptied reserve, whose chain on run 588 ends on the trigger: hits pay the shot
on the axis, and that lesson lifts the fire tendency at every angle. Agent `idea-scout` redesigned the trigger alone
— how the tank decides to fire or hold, and how its matches change that decision — with the pay, the world, the
eyes and the memory given as they are. Brief: the five game criteria, the game symptoms, the facts measured on the
trigger of 588 / 582 / 570 and on the world, the sixteen standing refusals of principle; blind to the fire head, to
the update and to the remedies tried. Nothing trained, nothing launched.

## Verdict

Three candidates: one stops at a refusal, one fails its limit on the recorded exports, one is not refuted by its two
readings and has no removal test without a probe played under it.

| candidate | what it is | archive | removal reading |
|---|---|---|---|
| one hidden draw per tank per match | training only: each tank draws $u \sim U(0,1)$ at birth, kept to its death, never shown to the network; it fires iff armed and $u < p$ ($p$ the fire probability). Across tanks a decision is still fired with probability $p$; the log-probability, the advantage, the update and the game are unchanged. Claimed link: tanks that hold their shells exist in the matches, a kept shell earns in their pay, the push on the off-axis shot turns negative | close but different, never tried: every archived correlated noise acted on the gun or the drive with the fire draw independent (AR(1), 533–538, removed on evidence, weakened); restraint was forced at inference only (585 save_9, 5 s: held − free −0.12 ± 0.13 / +0.03 ± 0.08; 571 save_48 fire gate −0.9 to −2.8 se), both in older worlds; fire noise summed over 30 decisions was credited off axis as much as on axis (571, 574). Under no refusal by name; near 2026-10-25 (« the agent must learn restraint itself ») | not refuted, tables below: a dry living tank is on a shot that lands 0.11–0.38 s of its 4–6 dry seconds; the shells fired in the top tenth of the fire probability hit at 0.23–0.38 at save_5 (all shells 0.05–0.31), 0.53 at save_11 and 0.65 at save_20 — the reserve holds from 0.5. Not run: the push on the off-axis shot under the draw needs a probe played under it |
| the trigger is the gun at rest | no fire button for the agent: a shot leaves when the tank is armed and its gun command moves the axis by less than 2° in the decision ($\lvert g_x\rvert < 0.111$, $\lvert g_y\rvert < 0.278$); the game applies it to the most probable command, the player keeps a button | close but different, never tried: on 570 save_36, 86–96 % of the well-aimed shots left with the gun moving and the hit did not depend on gun motion; cubic gun command (571) settled the gun and doubled the off-axis trigger. Under no refusal by name; dropping the fire head sits near 2026-12-13, whose row leaves the action open | fails its limit, table below: a gun off axis is at rest as often as a gun on axis (most probable command 0.45–0.82 against 0.34–0.81), so the parked gun fires; 0.35–0.67 of the hits are fired with the gun moving |
| the trigger counted from its own average | fire probability read from the fire logit minus its mean over the armed decisions, a running mean carried into the game | measured, not tried (`fire_logit_parts.md`, « common part removed », run 588) | stopped: a change of the fire head's read-out, inside the refusal of 2026-12-13 by the developer's verbatim and by the precedent of 2026-12-16 (« fire iff predicted hit ≥ 0.5 ») |

`ev=d7bac787 on=reward,episode,loss,hyperparams,action,probe`

## Readings

`.claude/skills/rl-hypothesis/scripts/trigger_candidate_readings.py` on
`outputs/train_588_ppo_liquid/probes/`: `save_{2,5}_side{550,1000}_laid_drawn_64ep_feat` (training's spawn),
`save_5_side550_built_64ep_feat`, `save_5_side1000_built_16ep_feat`, `save_{11,20}_side550_built_16ep` (game's
spawn). Train rules, sampled, 32 tanks, 10 shells. Share ± se clustered by tank life. Armed = can fire; angle = the
gun axis off the launch direction on the best target. Known answer on every export: the centred logit has mean 0 to
1e-16 and rebuilds `p_fire` to 1e-16. Scope: the policy as trained, not one retrained under a candidate.

### A dry living tank on a shot that lands (under 2°, under 150 m)

| save, spawn, side | share of dry decisions | of armed decisions | seconds per dry life |
|---|---|---|---|
| 2, training's, 550 / 1000 | 0.056 ± 0.004 / 0.022 ± 0.002 | 0.153 / 0.074 | 0.33 / 0.11 of 5.8 / 4.8 |
| 5, training's, 550 / 1000 | 0.064 ± 0.005 / 0.056 ± 0.003 | 0.227 / 0.173 | 0.29 / 0.34 of 4.5 / 6.1 |
| 5, game's, 550 / 1000 | 0.074 ± 0.004 / 0.027 ± 0.005 | 0.118 / 0.040 | 0.37 / 0.11 of 5.0 / 4.1 |
| 11, game's, 550 | 0.066 ± 0.008 | 0.196 | 0.31 of 4.7 |
| 20, game's, 550 | 0.088 ± 0.010 | 0.212 | 0.38 of 4.3 |

### Hit per shell of the shells fired above a quantile of the armed fire probability

| save, spawn, side | all shells | top half | top quarter | top tenth | top hundredth |
|---|---|---|---|---|---|
| 2, training's, 550 | 0.231 | 0.325 | 0.329 | 0.330 ± 0.011 | 0.451 ± 0.034 |
| 2, training's, 1000 | 0.084 | 0.128 | 0.182 | 0.283 ± 0.014 | 0.311 ± 0.042 |
| 5, training's, 550 | 0.313 | 0.361 | 0.361 | 0.378 ± 0.010 | 0.517 ± 0.029 |
| 5, training's, 1000 | 0.188 | 0.269 | 0.309 | 0.336 ± 0.010 | 0.318 ± 0.027 |
| 5, game's, 550 | 0.168 | 0.261 | 0.325 | 0.322 ± 0.010 | 0.424 ± 0.036 |
| 5, game's, 1000 | 0.051 | 0.085 | 0.137 | 0.228 ± 0.030 | 0.348 ± 0.064 |
| 11, game's, 550 | 0.218 | 0.350 | 0.430 | 0.525 ± 0.021 | 0.651 ± 0.065 |
| 20, game's, 550 | 0.249 | 0.411 | 0.552 | 0.646 ± 0.022 | 0.760 ± 0.051 |

### Gun command at rest, armed decisions

| save, spawn, side | most probable command, under 2° / 20° or more | sampled command, under 2° / 20° or more | hits fired with the gun moving |
|---|---|---|---|
| 2, training's, 550 | 0.785 / 0.820 | 0.533 / 0.430 | 0.456 ± 0.009 |
| 2, training's, 1000 | 0.807 / 0.822 | 0.402 / 0.234 | 0.495 ± 0.019 |
| 5, training's, 550 | 0.657 / 0.734 | 0.608 / 0.547 | 0.353 ± 0.007 |
| 5, training's, 1000 | 0.619 / 0.682 | 0.523 / 0.350 | 0.410 ± 0.011 |
| 5, game's, 550 | 0.602 / 0.702 | 0.516 / 0.314 | 0.406 ± 0.011 |
| 5, game's, 1000 | 0.607 / 0.680 | 0.449 / 0.270 | 0.376 ± 0.046 |
| 11, game's, 550 | 0.514 / 0.592 | 0.457 / 0.384 | 0.523 ± 0.018 |
| 20, game's, 550 | 0.342 / 0.454 | 0.319 / 0.206 | 0.668 ± 0.014 |

se of the rest shares 0.006–0.026.

### Fire tendency against its armed mean

Share of armed decisions whose fire logit is above the mean armed logit, under 2° / 5–20° / 20° or more: save_2
0.644 / 0.286 / 0.399 (side 550) and 0.613 / 0.281 / 0.270 (side 1000); save_5 training's spawn 0.719 / 0.527 / 0.542
and 0.723 / 0.299 / 0.339; save_5 game's spawn 0.743 / 0.351 / 0.292 and 0.692 / 0.370 / 0.363; save_11 0.813 /
0.315 / 0.304; save_20 0.821 / 0.203 / 0.250. Mean armed logit +1.05 to +1.28 at save_2, +1.53 to +2.41 at save_5,
+3.78 at save_11, +3.93 at save_20.

## World and trigger readings carried by the brief

Read by agent `archivist` on the same exports and on `metrics.csv`, inline scripts not kept; its known answers:
armed `p_fire` on / off axis of `fire_logit_parts.md` reproduced, cut pay 0.41–0.47.

- Hit per shell by angle at the shot, 588 save_5, training's spawn (under 2° / 2–5° / 5–10° / 10–20° / 20° or
  more): 0.639 / 0.300 / 0.012 / 0.003 / 0.0007 at side 550 (n 37 431), 0.466 / 0.078 / 0.0002 / 0.0009 / 0.000 at
  side 1000 (n 28 935). Untrained (582 save_0, born-laid): 0.395 / 0.099 / 0.015 / 0.002 / 0.000 and 0.232 / 0.018 /
  0 / 0 / 0. Under 2° by range (under 60 / 60–100 / 100–150 / 150–250 / beyond 250 m), side 550: 0.876 / 0.796 /
  0.578 / 0.351 / 0.251.
- Shells fired 20° or more off: 0.116 / 0.084 of all; 5° or more off: 0.33 / 0.31.
- Flight of the shells that hit: 2 / 4 decisions (median), 4 / 6 at the 90th percentile.
- Training's spawn, save_5: first dry decision at 3.2 / 2.4 s (median); 0.78 / 0.96 of tank-episodes go dry alive;
  the episode ends 0.0 / 0.1 s after the last armed living tank; 0.465 / 0.647 of living decisions are made dry.
- 0.968 / 0.883 of a tank's own hit and kill pay arrives before its first dry decision (save_2: 0.95 / 0.87).
- Firing rate of the tanks still armed, 588 `metrics.csv` (`fire / (1 − dry)`, ceiling 5 shots / s): 3.58 at 0–5 k,
  4.05 at 10–15 k, 4.46 at 20–30 k, 4.64 at 60–90 k, 4.97 at 150–200 k: most of the climb precedes save_2.
- 588 save_20 (540 k, game's spawn, side 550): armed `p_fire` 0.962 on axis, 0.881 at 20° or more, minimum 0.375,
  above 0.5 on 0.988 of the off-axis decisions.
