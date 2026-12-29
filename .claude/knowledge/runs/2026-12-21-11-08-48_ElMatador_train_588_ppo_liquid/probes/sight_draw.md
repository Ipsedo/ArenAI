# train_588 saves 1 and 5 — the match played under a fire draw tied to the sight

First idea of the reserve round (`../../../comparisons/2026-12-26_ideas-reserve.md`), picked by the developer for a probe
before any training. Each tank draws $\varepsilon \sim \mathcal{N}(0, I_{128})$ at the start of a match and fires iff armed and
$u_t < p_t$, $u_t = \Phi(\varepsilon \cdot (h_t - \bar h) / \lVert h_t - \bar h \rVert)$, $h_t$ the liquid cell's output, $\bar h$ its mean
over the armed decisions of the matches already played, $p_t$ the fire probability: alike sights get the same decision for the
whole match. Run 588 (`d7bac787`), save_1 (27 k) and save_5 (135 k), probed 2026-12-26 08:32 – 09:26 at `dcb39785` plus an
uncommitted probe option, not in the repo: `--fire_sight_draw --spawn laid_drawn --spawn_side 550 --seed 1 / 2 / 3`, 32 tanks, 10 shells, sampled, 258 and 516
matches; exports `save_1_side550_laid_drawn_sight_86ep_seed{1,2,3}`, `save_5_side550_laid_drawn_sight_172ep_seed{1,2,3}`,
the first match of each left out. Reference with a fresh draw per decision: `save_{1,5}_side550_laid_drawn_64ep_feat`.

## Verdict

**Unfavourable, not decided.** Tanks that fire on target and hold off target appear (0.02 of the lives against 0.001).
On target the lesson pushes the trigger up harder than a fresh draw does, rightly: firing there for the whole match
earns +0.27 to +0.29. Off target neither the pay nor the sign of the lesson is established. Two pieces are unread: the
birth of the trigger (save_0, before its rise of the first 27 k), and a critic trained under the draw.

The rule written before the launch blocked the idea if the shot 20° or more off was not pushed below −2 se, if the push
over all armed decisions was above the fresh draw's at both saves, or if the selective lives earned less by 2 se. By its
letter the first two block. The third is void: on tanks whose selective trigger is imposed at random
(`lone_selective_tank.md`) it reads −0.14 ± 0.34 where the known answer is +0.54 ± 0.21. The first depends on the
advantage's zero.

| push × 1000 per armed decision, trainer's advantage | save_1, sight draw | save_1, fresh | save_5, sight draw | save_5, fresh |
|---|---|---|---|---|
| under 5° | +128.2 ± 11.7 | +17.3 ± 5.0 | +39.7 ± 3.6 | +8.5 ± 2.3 |
| 20° or more | +29.6 ± 7.7 | +1.7 ± 4.5 | +19.5 ± 3.7 | +0.8 ± 3.8 |
| 20° or more, advantage centred on those decisions | −28.9 ± 8.2 | +2.8 ± 4.2 | −25.2 ± 3.8 | +1.1 ± 3.7 |
| all armed | +72.3 ± 6.6 | +7.9 ± 3.0 | +27.2 ± 2.6 | +5.1 ± 1.8 |

| fire − hold for the whole match at like sights, played return, first armed decision of a tank | save_1 | save_5 |
|---|---|---|
| under 5° | +0.292 ± 0.056 (5676 lives) | +0.267 ± 0.069 (11 589) |
| 10° or more | −0.092 ± 0.075 (1284) | −0.132 ± 0.131 (2381) |
| 20° or more | −0.085 ± 0.091 (649) | −0.156 ± 0.150 (1251) |

## Controls

- Fire equals « draw under $p$ » on all 755 474 armed rows; at a tank's first armed decision the draw's mean is
  0.51 / 0.50 and the fired share 0.704 / 0.859 for $p$ 0.713 / 0.855.
- Push reading, fresh draws, all armed, on runs whose answer is known: 591, which learns to hold, +0.0 ± 2.4 /
  −1.9 ± 1.9 / −1.1 ± 1.9 / −3.5 ± 1.6 (saves 5 / 8 / 11 / 15), 570 −3.0 ± 3.3 / −2.5 ± 1.4 (saves 9 / 19); 590, which
  does not, −0.1 ± 1.2 / +1.1 ± 1.2 (saves 8 / 11). No run trained under a held draw calibrates it there.
- Under the draw the tanks that hold stay armed and fill the armed decisions (fired less $p$: −0.53 / −0.33 on average
  at 20° or more, 0 under a fresh draw), while the trainer centres the advantage on every living row: the push off
  target takes its sign from that zero. The whole push stays positive once centred (+143.5 ± 6.5 / +50.7 ± 2.9) and on
  the first armed decisions alone (+167.3 ± 12.1 / +28.7 ± 6.3).

## Scope

- 588's fire head moves as one block at these saves (a push on-axis moves the off-axis logit by 0.83–1.02 of its own
  move, `../run.md`): the rise on target would carry the trigger off target with it. Whether it separates the two under
  this draw is not read.
- The advantage reaches about 2 s; what holding earns later enters it through the critic alone, and this critic, trained
  under fresh draws, prices a shell at 0. One run, one side, a policy never trained under the draw.
- Instruments: `fire_bias_gradient.py` and a disposable script, `sight_draw_pay.py`, not in the repo, on the three parts merged.
