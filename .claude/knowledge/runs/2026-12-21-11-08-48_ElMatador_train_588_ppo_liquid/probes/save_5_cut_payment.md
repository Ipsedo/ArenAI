# train_588 save_5 — what the payment at the cut, the long credit and the rest of the advantage each take from the turn's signal

Run 588 (`d7bac787`), save_5 (135 k), read 2026-12-22 23:00 on the exports of `save_5_why_no_turn.md`
(`save_5_side{550,1000}_laid_drawn_64ep` training's spawn, `save_5_side550_built_64ep_feat` and
`save_5_side1000_built_32ep` game's spawn; 32 tanks, 10 shells, sampled) and, at side 550 under the game's spawn,
saves 3 / 11 / 20 (32 / 16 / 16 episodes). One-off readings in the session's scratchpad, built on
`rl-hypothesis/scripts/aim_signal_dilution.py`. A replay on the exported policy and critic: it bounds the signal,
not what a training would do.

Push = covariance × 1000, in return units, between the standardised turret noise counted toward the nearest
enemy and a credit; corr = the same in sd units. Off view = gun 30° or more off the nearest enemy, in view = 5–30°.
Aim help = the shaping $c\,(\gamma \Phi' (1 - \text{end}) - \Phi)$, credited by GAE without the critic. ± = sd over
a bootstrap of episodes. No threshold was written before these readings; the two known answers were.

## What the code pays at a cut

`train_environment.cpp`: the potential is zeroed at a death and at the all-dry truncation, whose values are cut
too (`episode_cuts = dones + truncateds`); at the time limit it is kept and the value bootstrapped. No tank-episode
of these exports ends at the time limit: 0.65–0.96 end at the all-dry cut, the rest at a death. The last step then
pays $-\Phi$, the whole aim error left: +0.41 to +0.48 on average at the all-dry cut, +0.30 to +0.59 at a death,
in reward units where a hit is 3. Summed with $\gamma$ over the rest of the episode the aim help is $-\Phi_t$
whatever the tank does next.

Known answers, off view, sides 550 / 1000 training's then game's: the aim help credited at λ 1 as trained pushes
+0.17 ± 0.36 / −0.18 ± 0.28 / −0.09 ± 0.36 / +0.45 ± 0.42 (zero expected); shuffled noise corr −0.000 to +0.002
± 0.002–0.005.

## The aim help alone: push kept, spread doubled

Off view.

| aim help credited | training's, 550 | training's, 1000 | game's, 550 | game's, 1000 |
|---|---|---|---|---|
| λ 0.5, potential kept at the cut: push | +1.83 ± 0.11 | +2.78 ± 0.14 | +4.65 ± 0.13 | +4.27 ± 0.19 |
| λ 0.95, potential kept at the cut: push | +1.42 ± 0.17 | +2.59 ± 0.16 | +4.13 ± 0.18 | +4.25 ± 0.23 |
| λ 0.95, as trained: push | +0.94 ± 0.32 | +2.00 ± 0.24 | +3.59 ± 0.27 | +2.93 ± 0.56 |
| sd as trained / potential kept at the cut | 0.096 / 0.048 | 0.086 / 0.043 | 0.104 / 0.056 | 0.095 / 0.046 |

As trained the aim help keeps 0.51–0.77 of the push it has under a short credit without the payment; its own sd
doubles. The 3–9× fall of its correlation (`save_5_why_no_turn.md`, last section) is spread added to the aim help
more than push taken from it. By decisions left before the cut, the payment takes the push in the last 10
(0.13–0.16 of the off-view decisions): as trained −0.10 ± 0.67 to +1.68 ± 0.82 against +2.02 ± 0.22 to
+4.66 ± 0.44 with the potential kept.

## The whole advantage: removing both moves it by a fifth to a third

Corr of the whole advantage with the turret noise toward the enemy, events and critic as exported, the aim help
re-credited.

| off view | training's, 550 | training's, 1000 | game's, 550 | game's, 1000 |
|---|---|---|---|---|
| as trained | 0.0079 ± 0.0034 | 0.0103 ± 0.0033 | 0.0128 ± 0.0031 | 0.0303 ± 0.0048 |
| potential kept at the cut | 0.0090 ± 0.0032 | 0.0125 ± 0.0034 | 0.0137 ± 0.0029 | 0.0340 ± 0.0047 |
| kept at the cut, aim help at λ 0.5 | 0.0105 ± 0.0033 | 0.0137 ± 0.0031 | 0.0157 ± 0.0030 | 0.0360 ± 0.0049 |
| aim help removed | 0.0045 ± 0.0029 | 0.0002 ± 0.0033 | 0.0000 ± 0.0029 | 0.0080 ± 0.0047 |
| aim help × 10, as trained | 0.0117 ± 0.0037 | 0.0244 ± 0.0030 | 0.0363 ± 0.0027 | 0.0345 ± 0.0054 |
| aim help × 10, kept at the cut | 0.0269 ± 0.0033 | 0.0536 ± 0.0040 | 0.0639 ± 0.0034 | 0.0895 ± 0.0048 |

| in view | training's, 550 | training's, 1000 | game's, 550 | game's, 1000 |
|---|---|---|---|---|
| as trained | 0.033 ± 0.010 | 0.017 ± 0.006 | 0.031 ± 0.009 | 0.045 ± 0.008 |
| kept at the cut, aim help at λ 0.5 | 0.036 ± 0.009 | 0.022 ± 0.007 | 0.034 ± 0.010 | 0.049 ± 0.009 |
| aim help removed | 0.030 ± 0.009 | 0.007 ± 0.007 | 0.024 ± 0.009 | 0.035 ± 0.009 |

- With the payment at the cut removed and the aim help credited at λ 0.5, the off-view correlation goes from
  0.008–0.030 to 0.011–0.036: 0.8–1.2 sd of a cell (unpaired). The two losses read on the aim help alone do not carry to
  the advantage the actor receives.
- Off view the aim help is the only payer of the turn (0.000–0.008 without it); in view the hits and the critic
  pay it (0.007–0.035 without the aim help).
- At ten times its scale the aim help is 0.69–0.86 of the advantage's variance and the payment at the cut is then
  what caps the correlation (0.012–0.036 against 0.027–0.090).

## What the off-view advantage is made of

Share of Var(A) (covariance with A), then push, training's 550 / training's 1000 / game's 550:

| source | share of Var(A) | push |
|---|---|---|
| own hits and kills | 0.52 / 0.35 / 0.59 | +0.11 / −0.02 / −0.37 |
| hits taken and death | 0.25 / 0.18 / 0.17 | +0.37 / −0.07 / −0.39 |
| critic ($\gamma V' - V$) | 0.22 / 0.42 / 0.22 | +0.87 / +0.13 / +0.77 |
| aim help, steps | 0.03 / 0.04 / 0.04 | +1.42 / +2.59 / +4.14 |
| aim help, payment at the cut | −0.02 / +0.01 / −0.02 | −0.48 / −0.59 / −0.54 |

Dry tanks are 0.60 / 0.71 / 0.63 of the off-view decisions: sd(A) 0.119 / 0.106 / 0.132, corr 0.022 / 0.019 /
0.030. Armed: sd(A) 0.430 / 0.322 / 0.423, corr 0.004 / 0.007 / 0.007. On dry tanks off view the turn's
correlation is at the level read in view on all tanks (0.017–0.033), where the turret does close on the enemy.

## The trigger

Push of the fire noise (fire − p_fire) on armed decisions, from the aim help: as trained −0.01 ± 0.15 / +0.03 ±
0.11 / −0.27 ± 0.15 / +0.06 ± 0.19, with the potential kept at the cut −0.12 ± 0.14 / +0.05 ± 0.10 / −0.24 ± 0.15
/ −0.00 ± 0.18: the payment at the cut does not pay the shot (as 580's `trigger_level_cause.md`, re-read under the
born-laid spawn). From the whole advantage with the gun 30° or more off the nearest: +1.49 ± 0.83 / +1.56 ± 0.67
under training's spawn, +0.51 ± 0.71 / +0.15 ± 0.69 under the game's.

## Other saves, game's spawn, side 550

Off view, whole advantage as trained / aim help removed: save_3 (81 k) 0.011 ± 0.005 / −0.000 ± 0.005; save_11
(297 k) 0.007 ± 0.007 / 0.003 ± 0.007; save_20 (540 k) 0.016 ± 0.005 / 0.006 ± 0.004. Aim help alone, as trained
against kept at the cut (λ 0.95): push +3.88 ± 0.45 / +4.41 ± 0.27, +1.03 ± 0.42 / +2.30 ± 0.38, +2.97 ± 0.53 /
+3.92 ± 0.36. Payment at the all-dry cut +0.47 to +0.49 at the three saves.

## Stands

- Refuted as what holds the turn's signal down in the advantage: the payment at the cut and the credit over
  λ 0.95, alone or together, at the aim help's present scale (limit value: both removed, off view 0.011–0.036).
- Established: off view the aim help is the turn's only payer and weighs 0.03–0.04 of the advantage's variance;
  the rest is own hits and kills, hits taken and the critic, none of which pays the turn.
- Not measured: the turret head's gradient step off view against in view (the per-decision correlation on dry
  tanks off view equals the in-view one, so the size of the signal alone does not separate the two); the same
  readings on a second training.
