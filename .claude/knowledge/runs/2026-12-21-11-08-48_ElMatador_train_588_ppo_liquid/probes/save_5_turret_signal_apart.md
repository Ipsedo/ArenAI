# train_588 save_5 — the turret's learning signal taken apart, and the head's step along the readable side

Run 588 (`d7bac787`), save_5 (135 k), read 2026-12-22 23:10–23:40 on the exports of `save_5_why_no_turn.md`
(`save_5_side{550,1000}_laid_drawn_64ep` training's spawn, `save_5_side550_built_64ep_feat` and
`save_5_side1000_built_32ep` game's spawn; 32 tanks, 10 shells, sampled). One-off readings in the session's
scratchpad (`advantage_apart.py`, `turret_reader_step.py`), built on `rl-hypothesis/scripts/aim_signal_dilution.py`.
A replay on the exported policy and critic: it bounds the signal, not what a training would do. No threshold was
written before these readings; the known answers of the second one were.

corr = correlation between the standardised turret noise counted toward the nearest enemy and a credit. Off view =
gun 30° or more off the nearest enemy, in view = 5–30°. The advantage is the sum of five GAE credits (γ 0.998,
λ 0.95): own hits and kills, hits taken and death, the critic ($\gamma V' - V$), the aim help's steps, the aim
help's payment at the cut. ± = sd over a bootstrap of episodes. Ceiling = corr with the aim error two decisions
later minus now.

## Each part at its limit value, off view

Columns: training's spawn 550 / training's 1000 / game's 550 / game's 1000.

| kept in the advantage | aim help as trained | payment at the cut removed | + aim help credited at λ 0.5 |
|---|---|---|---|
| everything (as trained) | 0.008 / 0.010 / 0.013 / 0.030 | 0.009 / 0.013 / 0.014 / 0.034 | 0.011 / 0.014 / 0.016 / 0.036 |
| critic removed | 0.005 / 0.010 / 0.010 / 0.030 | 0.006 / 0.013 / 0.012 / 0.051 | 0.007 / 0.015 / 0.014 / 0.057 |
| hits taken removed | 0.007 / 0.011 / 0.015 / 0.030 | 0.008 / 0.013 / 0.016 / 0.034 | 0.010 / 0.015 / 0.018 / 0.037 |
| own hits and kills removed | 0.008 / 0.011 / 0.019 / 0.027 | 0.010 / 0.014 / 0.020 / 0.032 | 0.011 / 0.015 / 0.023 / 0.033 |
| own hits and kills only | 0.004 / 0.012 / 0.013 / 0.033 | 0.006 / 0.017 / 0.015 / 0.067 | 0.007 / 0.019 / 0.018 / 0.083 |
| hits taken only | 0.007 / 0.014 / 0.020 / 0.027 | 0.009 / 0.021 / 0.023 / 0.056 | 0.011 / 0.024 / 0.028 / 0.066 |
| critic only | 0.008 / 0.012 / 0.022 / 0.027 | 0.010 / 0.016 / 0.025 / 0.032 | 0.012 / 0.017 / 0.029 / 0.034 |
| aim help alone | 0.010 / 0.023 / 0.035 / 0.031 | 0.030 / 0.060 / 0.073 / 0.094 | **0.086 / 0.146 / 0.196 / 0.213** |
| ceiling | | | 0.096 / 0.158 / 0.216 / 0.233 |

se of a cell 0.002–0.006 (0.017 on one). sd of the credits off view: own hits, hits taken and critic together
0.151–0.301; the aim help as trained 0.086–0.104, payment at the cut removed 0.043–0.056, credited at λ 0.5
0.019–0.024.

- No part removed alone lifts the signal: 0.005–0.034 against 0.008–0.030 as trained. With all but one removed it
  is 0.007–0.094. It reaches 0.9 of the ceiling only with the three event credits, the payment at the cut and the
  long credit all removed.
- In view the same limit gives 0.088 / 0.125 / 0.155 / 0.134 against 0.033 / 0.017 / 0.031 / 0.045 as trained
  (ceiling 0.094 / 0.138 / 0.162 / 0.147).

## The head's step along the readable side: within noise in view and off view

`turret_reader_step.py`, game's spawn, side 550, 64 episodes, 161 082 decisions. A linear reader of the enemy's
side is fitted on the head's 128 inputs (out-of-fold by episode); the step is the surrogate's gradient on the
turret mean's last layer projected on that reader, × 1000. Known answers: an advantage that pays the noise toward
the enemy gives +1255 ± 407 (reader fitted in view, AUC 0.729) and +1341 ± 178 (fitted off view, AUC 0.610); a
shuffled advantage +64 ± 58 and −39 ± 28.

| advantage | reader fitted in view | reader fitted off view |
|---|---|---|
| as trained | +59 ± 71 | −21 ± 53 |
| aim help | −11 ± 19 | +5 ± 12 |
| own hits and kills | +81 ± 75 | −25 ± 63 |
| hits taken and death | +15 ± 24 | −6 ± 14 |
| critic | −25 ± 49 | +5 ± 28 |

- The step's sd is 4–6 % of the paying advantage's step; the per-decision correlation (0.013 off view, 0.031 in
  view) predicts +17 and +39. Neither bucket is resolved, and the reading does not separate in view from off view.
  Resolving 0.013 at 2 sd needs about 40 times the export.
- The turret mean follows the reader at corr +0.46 in view and +0.03 off view.
- A plain gradient step of the head on its raw inputs, cross-fitted on halves of the episodes, fails its known
  answer on this export (paying advantage +496 ± 2158 in view): not read.

## Stands

- Established on this save, as a replay: off view the turret's signal is held down by every part of the advantage
  at once — the three event credits (sd 0.15–0.30 against 0.02 for the aim help's short credit), the payment at the
  cut, the credit over λ 0.95 — and removing any one of them alone leaves it at 0.005–0.034.
- Undecided: the head's gradient step off view against in view, at 64 episodes.
- Not measured, here or in the archive: a training of the current network whose turret receives the aim help alone
  on a short credit, read on the off-view turn. No archived run held together a high as-trained correlation, a
  readable bearing and an off-view reading (568 / 569 at share 0.86–0.90: off-view turn not read; 545 / 546: no
  panorama; 574: cubic command). The one bench (555, older encoder, one-step) learns the side of an off-view enemy
  at a correlation of 0.1 over 834 k decisions and stays at chance at 0.05.

## 2026-12-23 00:25 — three candidate turret signals, replayed on the same exports

`candidate_signals.py` (scratchpad). Candidates from agent `idea-scout`, each for the turret head alone. corr with
the turret noise toward the nearest enemy, training's spawn 550 / 1000 then game's 550 / 1000. Floor written
before the reading: the bench's 0.1 (555: side learned at 0.1 over 834 k decisions, chance at 0.05).

| signal | off view | in view |
|---|---|---|
| as trained | 0.008 / 0.010 / 0.013 / 0.030 | 0.033 / 0.017 / 0.031 / 0.045 |
| aim progress: $\lvert\psi_t\rvert - \lvert\psi_{t+2}\rvert$, target frozen (0.96–0.97 of the rows kept) | 0.370 / 0.562 / 0.532 / 0.607 | 0.363 / 0.566 / 0.525 / 0.607 |
| the same over 5 / 10 decisions | 0.155–0.294 / 0.103–0.183 | 0.156–0.280 / 0.101–0.174 |
| twin gun: $\lvert\psi_t + c\tanh\mu_t\rvert - \lvert\psi_t + c\,a_t\rvert$, $c$ 5.5° ($c$ 18°: −0.005 to −0.009) | 0.652 / 0.837 / 0.814 / 0.884 | 0.766 / 0.885 / 0.876 / 0.898 |
| events minus a judge of the geometry, one step | 0.001 / 0.003 / 0.006 / 0.013 | 0.058 / 0.074 / 0.070 / 0.075 |

$\psi$ = yaw off the nearest enemy, $a$ the sampled turret command, $\mu$ its mean before tanh. se 0.003–0.010
(0.025 on one in-view cell). The judge is a two-layer regression of the discounted event return on twelve
quantities of the tank's own geometry (yaw, pitch, range, best-laid angle and range, reserve, cooldown, living and
armed tanks, step), out of fold by episode: R² 0.33 / 0.33 / 0.36 / 0.18; not the whole arena.

- The yaw's own progress agrees with the move at 0.37–0.61, above the potential's two-decision change
  (0.096–0.233, which carries the elevation).
- The judge fails off view (0.001–0.013, under the as-trained level): its value is flat in the yaw for a dry tank
  (−0.09 to +0.04 at every yaw) and for an armed one beyond 30° (+0.01 to +0.24 against +0.70 to +1.37 within 5°).
  In view, armed, it gives 0.090–0.133.
- None of the three is read on the trigger. Not measured: the head's update under any of them.
