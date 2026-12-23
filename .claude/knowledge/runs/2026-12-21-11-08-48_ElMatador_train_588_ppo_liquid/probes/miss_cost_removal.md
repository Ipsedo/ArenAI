# train_588, train_582 — removal test of a cost on the missed shell

The developer re-opened a price on a shell on 2026-12-23 (`docs/decisions.md`) and stated its form: on the missed
shot. Read the same day on recorded exports, nothing trained: $r' = r - m$ per shell of the tank reported landed
without a hit, charged on the decision where it lands; $m$ in reward units (a hit pays 0.42–0.45, 0.47–0.50 with
the kill). `rl-hypothesis/scripts/miss_cost_removal.py <save> <prefix>` (2 s per 64-episode export): the trainer's
advantage rebuilt as in `fire_bias_gradient.py`, linear in the reward, $A_m$ = normalise(raw $- m M$), $M$ the
GAE-discounted count of the tank's misses / return sd; limit $m = \infty$ = normalise($-M$); exported critic,
trained without the cost. Exports: 588 `save_{0,1,2,5}_side{550,1000}_laid_drawn_64ep_feat` (training's spawn),
582 `save_3_side{550,1000}_built_2048ep` (guns north, first 900 000 rows, about 500 episodes). Known answer:
$m = 0$ gives `fire_bias_gradient.py`'s push (+16.89 ± 3.84 within 5° at 588 save_2 side 550).

## Verdict

Fails, on both rules of the plan's T1 and on every export: no $m$ pushes the shot 20° or more off down beyond 2 se
while keeping the push of the shot within 5° above +2 se, and under every $m$ the off-axis logit still follows
the on-axis one in the head's exact step. The cost moves the level: the push summed over all armed decisions
changes sign at $m$ ≈ 0.05–0.1 at birth, 0.1–0.2 at 54–135 k, under 0.05 with guns north, and beyond it the
trigger is pushed down on the axis as far as off it. At the limit the shot within 2° is charged too (−34 to −3.5).
What remains at the limit is the head moving every angle alike: a price sets the level, not the angle.

## Push per armed decision × 1000 under $m$, sides 550 / 1000

| export | angle | hit per landed shell | $m$ = 0 | 0.05 | 0.1 | 0.2 | 0.44 | $\infty$ |
|---|---|---|---|---|---|---|---|---|
| 588 save_0 | under 5° | 0.18 / 0.08 | +32.1 ± 5.4 / +20.9 ± 5.0 | +22.1 ± 5.3 / +9.0 ± 4.9 | +11.3 ± 5.2 / −2.6 ± 5.0 | −6.6 ± 5.0 / −19.7 ± 5.1 | −25.5 ± 4.8 / −35.1 ± 5.4 | −41.1 ± 4.9 / −45.7 ± 5.6 |
| 588 save_0 | 20° or more | 0 / 0 | +5.9 ± 5.5 / +0.5 ± 5.8 | −2.0 ± 5.6 / −10.0 ± 5.8 | −9.5 ± 5.7 / −19.1 ± 5.9 | −20.0 ± 5.8 / −30.7 ± 6.0 | −28.5 ± 5.9 / −38.5 ± 6.1 | −32.2 ± 5.8 / −40.3 ± 6.1 |
| 588 save_0 | all armed | 0.07 / 0.03 | +12.9 ± 2.4 / +5.6 ± 2.4 | +3.8 ± 2.4 / −3.4 ± 2.4 | −5.1 ± 2.5 / −11.6 ± 2.5 | −18.3 ± 2.5 / −22.5 ± 2.5 | −30.0 ± 2.5 / −30.9 ± 2.6 | −37.0 ± 2.5 / −34.6 ± 2.7 |
| 588 save_2 | under 5° | 0.37 / 0.17 | +16.9 ± 3.8 / +13.2 ± 5.7 | +14.2 ± 3.8 / +6.7 ± 5.7 | +11.1 ± 3.8 / +0.4 ± 5.7 | +4.9 ± 3.5 / −8.2 ± 5.4 | −4.4 ± 3.1 / −16.1 ± 5.0 | −15.5 ± 2.9 / −22.4 ± 4.7 |
| 588 save_2 | 20° or more | 0 / 0 | +6.0 ± 5.8 / +5.9 ± 5.3 | +4.4 ± 6.2 / −0.4 ± 5.7 | +2.6 ± 6.6 / −6.0 ± 6.3 | −0.6 ± 7.2 / −13.1 ± 7.2 | −5.0 ± 7.6 / −18.8 ± 7.7 | −9.4 ± 7.0 / −22.4 ± 7.8 |
| 588 save_2 | all armed | 0.23 / 0.08 | +9.1 ± 2.6 / +5.7 ± 3.1 | +6.9 ± 2.6 / −1.0 ± 3.2 | +4.4 ± 2.6 / −6.9 ± 3.2 | −0.2 ± 2.5 / −14.4 ± 3.2 | −6.4 ± 2.4 / −20.3 ± 3.1 | −12.9 ± 2.2 / −23.8 ± 3.0 |
| 588 save_5 | under 5° | 0.47 / 0.27 | +8.5 ± 2.3 / +7.5 ± 3.1 | +7.5 ± 2.3 / +5.5 ± 3.2 | +6.4 ± 2.3 / +3.4 ± 3.1 | +4.1 ± 2.2 / −0.5 ± 3.0 | −0.0 ± 1.8 / −5.7 ± 2.7 | −5.8 ± 1.4 / −10.5 ± 2.5 |
| 588 save_5 | 20° or more | 0.001 / 0 | +0.8 ± 3.8 / −0.2 ± 5.2 | −0.6 ± 3.9 / −2.4 ± 5.4 | −2.0 ± 4.0 / −4.5 ± 5.7 | −4.2 ± 4.2 / −7.6 ± 6.2 | −6.8 ± 4.3 / −10.6 ± 6.6 | −8.3 ± 4.1 / −11.3 ± 6.4 |
| 588 save_5 | all armed | 0.31 / 0.19 | +5.1 ± 1.8 / +4.2 ± 2.3 | +3.9 ± 1.8 / +2.2 ± 2.3 | +2.6 ± 1.8 / +0.1 ± 2.3 | +0.2 ± 1.7 / −3.5 ± 2.3 | −3.4 ± 1.5 / −7.6 ± 2.1 | −7.4 ± 1.3 / −10.7 ± 2.0 |
| 582 save_3 | under 5° | 0.059 / 0.012 | +16.2 ± 2.8 / +2.1 ± 2.3 | −6.8 ± 2.6 / −25.2 ± 2.5 | −21.7 ± 2.4 / −36.0 ± 2.7 | −32.9 ± 2.4 / −41.6 ± 2.9 | −38.5 ± 2.4 / −43.6 ± 3.0 | −41.8 ± 2.4 / −44.4 ± 3.0 |
| 582 save_3 | 20° or more | 0 / 0 | −1.4 ± 1.1 / −0.3 ± 1.4 | −9.6 ± 1.3 / −11.1 ± 1.6 | −13.8 ± 1.4 / −15.2 ± 1.7 | −16.1 ± 1.5 / −17.2 ± 1.8 | −16.6 ± 1.6 / −17.8 ± 1.9 | −16.4 ± 1.5 / −17.9 ± 1.9 |
| 582 save_3 | all armed | 0.023 / 0.004 | +2.9 ± 1.1 / +0.3 ± 1.0 | −11.4 ± 1.0 / −17.4 ± 1.1 | −19.5 ± 1.0 / −24.3 ± 1.2 | −24.7 ± 1.1 / −27.7 ± 1.3 | −26.7 ± 1.1 / −28.9 ± 1.3 | −27.4 ± 1.1 / −29.2 ± 1.3 |

Window of $m$ per export, on the tested values (0.05, 0.1, 0.2, 0.44, 1, $\infty$): the shot 20° or more off below
−2 se from 0.2 / 0.1 at 588 save_0, never / from 0.44 at save_2, at $\infty$ only / never at save_5, from 0.05 on
582; the shot within 5° above +2 se up to 0.1 / at 0 only at save_0, up to 0.1 / at 0 only at save_2 and save_5,
at 0 only on 582. The two never hold together.

## The head's exact step under $m$, × 1000 on the mean logit: on axis / off axis / their gap

| export | $m$ = 0 | 0.05 | 0.1 | 0.2 | 0.44 | $\infty$ |
|---|---|---|---|---|---|---|
| save_0, 550 | +160 / +171 / −11 ± 3 | +34 / +35 / −1 | −89 / −97 / +9 | −267 / −289 / +22 | −423 / −457 / +34 | −512 / −552 / +40 |
| save_0, 1000 | +51 / +52 / −1 ± 4 | −71 / −81 / +10 | −181 / −202 / +20 | −325 / −358 / +33 | −432 / −474 / +42 | −472 / −516 / +44 |
| save_1, 550 | +261 / +243 / +17 ± 8 | +106 / +97 / +9 | −49 / −49 / +1 | −294 / −281 / −13 | −541 / −513 / −28 | −700 / −663 / −38 |
| save_1, 1000 | +188 / +184 / +5 ± 5 | −59 / −59 / +1 | −237 / −234 / −2 | −406 / −401 / −5 | −512 / −505 / −7 | −581 / −572 / −9 |
| save_2, 550 | +259 / +230 / +29 ± 10 | +210 / +180 / +30 | +155 / +124 / +31 | +48 / +20 / +29 | −107 / −128 / +21 | −282 / −287 / +5 |
| save_2, 1000 | +119 / +71 / +48 ± 21 | −35 / −94 / +59 | −168 / −234 / +65 | −337 / −404 / +67 | −468 / −529 / +61 | −545 / −591 / +46 |
| save_5, 550 | +216 / +188 / +27 ± 10 | +173 / +149 / +24 | +127 / +106 / +20 | +36 / +24 / +12 | −102 / −101 / −2 | −265 / −245 / −21 |
| save_5, 1000 | +123 / +115 / +8 ± 23 | +54 / +53 / +1 | −16 / −10 / −6 | −134 / −117 / −17 | −269 / −239 / −29 | −362 / −326 / −36 |

se of the two moves 33–38 at save_0, 60–107 after; of the gap as at $m$ = 0.

## The shells the cost does not reach

Fired shells never reported landed (the shooter dead, or the episode cut while they fly): 0.21 / 0.22 of all at
588 save_0, 0.05 / 0.08 at save_2, 0.06 / 0.06 at save_5, 0.34 / 0.32 on 582 save_3; among the shells fired 20° or
more off 0.31 / 0.33, 0.11 / 0.17, 0.09 / 0.14 and 0.55 / 0.52; among those fired within 2°, 0.001 to 0.025.
Flight of a reported miss: median 0.2 / 0.5 s, 90th percentile 1.0 / 2.3 s, 0.04 / 0.12 landing after 1.9 s (588
save_5).

## Earlier worlds

Agent `archivist`, 2026-12-23: a cost at the landing or at the shot was trained from 2025-12 to 2026-11 (miss cost
0.01–0.4 at landing in 07–08; 0.03 on every landed shell, run 471: fire probability 0.001 at 108 k; 0.03–0.09 at
the shot, runs 465–491: extinction, or a flat level with the reserve emptied), never in HEAD's world; its recorded
reading: « the level follows the sign of the mean shot while the head does not read the angle ».
