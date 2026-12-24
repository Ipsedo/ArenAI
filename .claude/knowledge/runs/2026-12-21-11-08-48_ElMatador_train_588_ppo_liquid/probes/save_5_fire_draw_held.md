# train_588 save_5 — the match played under one fire draw per tank

Candidate of the trigger round (`../../comparisons/2026-12-23_ideas-trigger.md`), picked by the developer for a
measurement before any training: each tank draws $u \sim U(0,1)$ at its birth and fires iff armed and $u < p$,
$p$ its fire probability. Run 588 (`d7bac787`), save_5 (135 k), probed 2026-12-23 23:09 – 2026-12-24 01:24 with
`arenai_agent_probe --fire_draw_every 100000` (`9f569a7a`), training's spawn, side 550, sampled, 32 tanks,
10 shells: `save_5_side550_laid_drawn_256ep_drawheld` (256 episodes, 135 min, 6.04 M live rows, 600 848 armed);
placebo `save_5_side550_laid_drawn_64ep_draw1` (`--fire_draw_every 1`, 4 min 24 s); timed slice
`save_5_side550_laid_drawn_8ep_drawheld`. `rl-hypothesis/scripts/fire_bias_gradient.py` (20 s) and
`fire_draw_pay.py` (9 s).

## Verdict

Refuted on this save and side. Rule written before the launch (the draw gives the kept shell a price ⟹ the shot
20° or more off pushed below −2 se, the shot within 5° kept above +2 se, the tanks that keep their shells scoring
more hits per match): the shot 20° or more off reads +0.3 ± 4.5, the shot within 5° +139.8 ± 9.9, and a tank
earns less the more it holds (slope of its own hit and kill pay on its draw −0.59 ± 0.11). Under the draw the
push summed over all armed decisions is +73.2 ± 5.4, against +5.1 ± 1.8 under a fresh draw per decision: the
signal would lift the trigger harder. Side 1000 not run: the launch rule kept it for a side 550 that did not
decide against. Scope: one save, one side, a policy and a critic never trained under the draw.

Known answer met on the placebo: push within 5° +4.3 ± 2.5 and over all armed decisions +3.5 ± 1.8, against
+8.5 ± 2.3 and +5.1 ± 1.8 on the recorded export (1.2 and 0.6 se apart); fire equals « draw under $p$ » on every
armed row; 384 draws uniform (mean 0.49, 0.078 above 0.9).

## Push per armed decision × 1000 under the draw

| angle | n | whole | events' part | aim help's (cut included) | critic's |
|---|---|---|---|---|---|
| under 5° | 277 067 | +139.8 ± 9.9 | +89.5 ± 9.1 | −22.6 ± 1.9 | +67.8 ± 5.7 |
| 5–10° | 90 818 | +31.7 ± 6.6 | +21.7 ± 6.2 | −43.6 ± 3.2 | +47.9 ± 4.4 |
| 10–20° | 81 115 | +28.5 ± 6.3 | +35.9 ± 7.3 | −50.6 ± 3.2 | +37.1 ± 4.9 |
| 20° or more | 151 848 | +0.3 ± 4.5 | +21.7 ± 5.0 | −69.1 ± 2.5 | +41.3 ± 3.5 |
| all armed | 600 848 | +73.2 ± 5.4 | +54.9 ± 5.4 | −41.3 ± 1.2 | +54.0 ± 3.4 |

## What a tank earns per match, by its draw

| draw | tank-episodes | decisions lived | shells fired | hits scored | hit per landed shell | own hit and kill pay | events' pay | died |
|---|---|---|---|---|---|---|---|---|
| 0–0.55 | 4557 | 717 | 19.8 | 5.87 ± 0.08 | 0.310 | +2.93 ± 0.04 | +1.76 ± 0.05 | 0.35 |
| 0.55–0.9 | 2870 | 729 | 19.4 | 5.87 ± 0.10 | 0.315 | +2.93 ± 0.05 | +1.76 ± 0.06 | 0.36 |
| 0.9–0.96 | 484 | 792 | 16.8 | 5.60 ± 0.25 | 0.343 | +2.79 ± 0.13 | +1.60 ± 0.15 | 0.37 |
| 0.96–1 | 281 | 1044 | 0.3 | 0.11 ± 0.05 | 0.419 | +0.05 ± 0.03 | −1.20 ± 0.09 | 0.43 |

A tank fires about 20 shells per match from its 10: at 0.31 hit per landed shell and 2 shells back per hit the
reserve nearly refills itself at this side. Matches: 1112 decisions on average, 0.54 of them reach the 180 s
limit (a tank whose draw is above every $p$ never fires and holds the match open); on the 8-episode slice 0.60 of
the armed decisions came from the tanks drawn above 0.9.
