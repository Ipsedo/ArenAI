# Positive control of the removal test T1 (2026-12-16)

Asked by the developer (« Valider le juge »). Instrument `.claude/skills/rl-hypothesis/scripts/judge_positive_control.py`
(< 1 min, no launch), exports and cells of `dense_candidates_replay.py`, saves 9 / 19 / 36 / 56 side 500. Oracle rewards
from the exported bearing of the nearest enemy: income $-|y_{t+1}|/180$, potential $(|y_t| - |y_{t+1}|)/180$, on the
λ-return (γ 0.998, λ 0.95) and one step.

**The turn cells are valid, the fine-lay cells are not: the most direct aim reward possible fails the fine lay under
60 m at every save, even one step after the decision. No verdict of T1 on the fine lay says anything about a reward.**

| cell, all episodes, se | income λ | income one step | potential one step |
|---|---|---|---|
| turn 0–60 m (s9 / s19 / s36 / s56) | +2.7 / +4.8 / +1.9 / +2.2 | +4.4 / +4.7 / +2.3 / +4.3 | +16.9 / +16.5 / +9.0 / +13.7 |
| turn 60–100 m | +5.5 / +8.4 / +2.3 / +2.5 | +7.8 / +12.1 / +5.0 / +4.5 | +32.9 / +36.4 / +16.4 / +22.4 |
| lay 0–60 m | +1.7 / −2.8 / +1.5 / +0.2 | +1.3 / +0.2 / +0.1 / −0.2 | +1.3 / +0.1 / +0.1 / −0.2 |
| lay 60–100 m | −0.2 / +0.0 / −0.8 / +1.0 | +2.2 / +2.5 / +2.6 / +1.5 | +2.0 / +2.5 / +2.6 / +1.6 |

Why (scratch reading, same exports): within 5° under 60 m the gun's error changes sign at the next decision 0.34–0.44 of
the time, 0.44–0.56 when the noise pushes toward the target by more than 1 sd. The cell orients the noise « toward the
target »; on an over-correcting servo that pushes past it, so the gesture the cell credits is not a better lay. Reading
the error 2 or 3 decisions later (the one-frame lag) does not restore it (−1.5 to +1.0 se).

Consequences: the fine-lay verdicts of `dense_candidates_replay.md`, `dense_round2_replay.md` and every earlier
« fine lay not credited » reading of T1 are void; the turn verdicts stand. The potential, credited +9 to +36 se one step
and +2.5 to +11.6 on the λ-return in the turn cells, is not « nearly null » under this test.

## Corrected fine-lay cell and label check (2026-12-16, `judge_validation.py`, < 2 min)

Corrected cell: the canon_x noise oriented toward 0 from where the mean command leaves the error ($y_{mean} = y_{t+1} -
b(a - \tanh\mu)$, $b$ the fitted yaw response, 2.0–7.7° per unit action), within 5°, armed.

**At the learning saves the corrected cell sees a lay one step after (oracle +3.5 to +10.9 se at save_19), on the
λ-return it does not, even for the oracle (≤ +2.1 se at every save). The rule « fine lay > +2 se on the λ-return » was
out of reach of any reward; under the corrected cell the run's event reward credits the lay at saves 9 / 19 (60–100 m
+3.4 / +3.2 se, 0–60 m +3.5 at save_9).**

| corrected lay, se all / even / odd | oracle one step | oracle λ | run's reward λ |
|---|---|---|---|
| 0–60 m s9 / s19 / s36 / s56 | +1.7 / +3.5 / +0.6 / +1.1 | −0.6 / +1.4 / +0.8 / +0.5 | +3.5 / +1.4 / −0.1 / +1.2 |
| 60–100 m | +5.0 / +5.8 / +1.8 / +0.4 | −0.2 / +0.6 / −0.3 / +0.9 | +3.4 / +3.2 / +1.8 / +0.5 |
| 100–150 m | +3.1 / +10.9 / +2.7 / +4.9 | −0.7 / +2.1 / −0.2 / −2.3 | +0.5 / +0.3 / +1.7 / +1.2 |

Late saves: σ canon_x within 5° 0.043–0.049 and $b$ 2–4° ⟹ a decision's noise moves the gun ≈ 0.1–0.2°, under the
power of 12–24 episodes even one step.

Label check, fire cells on the λ-return (all episodes), rewards whose game verdict on the reserve is known:

| cell, s9 / s19 / s36 / s56 | run 570 | 561-like (+ potential of P) | 574 (landed-shell pass reward) | 575-like (574 + 0.1 a P) |
|---|---|---|---|---|
| fire 20° or more off | +1.3 / +1.7 / −0.6 / +2.1 | +1.2 / +1.5 / −0.7 / +1.7 | −3.9 / −6.4 / −5.0 / −2.8 | −4.2 / −5.5 / −4.6 / −2.8 |
| fire at an empty centre | −0.5 / −0.6 / −1.2 / +0.4 | −0.4 / −0.6 / −1.2 / +0.5 | −2.8 / −3.0 / −1.6 / −0.7 | −2.7 / −2.9 / −1.6 / −0.3 |
| fire at a decor shape | +0.8 / +1.7 / −0.5 / +1.9 | +0.8 / +1.6 / −0.5 / +1.8 | +0.1 / +1.2 / −0.9 / +0.9 | +0.3 / +1.3 / −0.9 / +0.8 |
| fire aligned < 100 m | +2.8 / +0.7 / +3.8 / +0.3 | +2.5 / +0.5 / +4.0 / −0.1 | +0.8 / −2.6 / +1.2 / −1.1 | −0.1 / −2.7 / +0.8 / −1.7 |

Game (dry at 30 s): 574 s20 0.04 best, 570 middle, 575 s11 0.65 worst, 561 s21 0.28 vs 557 0.57. Agrees: 574 charges the
off-axis shot, 570 does not. Misses: the 561 potential changes no fire cell; 575-like reads as 574 (its virtual shell's
well and weight not reproduced, cubic command and aim shaping confounded) ⟹ label check passed on 1 of 3, 2 unresolved.
No reward read credits or charges the shot at a decor shape beyond 2 se.

## Label check with 561's and 575's rewards rebuilt from their commits (2026-12-16, `judge_validation.py`, ≈ 1 min)

**The fire cells fail the label check: 2 orderings of 3 wrong. 561's potential leaves every fire cell where the event
reward puts it (it never moves with the trigger), and 575's reward charges the shot 20° off where the game says its
reserve was the worst. By the rule of J2 the fire cells are not kept: no offline evaluator of the reserve exists.**

Rebuilt from the launch commits, on 570's exports (the only ones with positions and rewards; 557's lack positions,
561's lack rewards): 561 (`bff34760`) = run's reward $+ \gamma\Phi'(1-\text{end}) - \Phi$, $\Phi = 0.3(1-\prod_j(1-p_j))$,
$p_j$ the chance that the ballistic shell from the muzzle passes within 4 m × 2.4 m of enemy $j$ under a 10° normal
dispersion, path clear of the terrain; 575 (`abdbde2a`) = $h + k + b + x + \sum R(m) + 0.01\,R(v)$ while alive, $v$ the
gun line's miss (range × angle to the launch direction, no lead) on the best-laid enemy in sight. The earlier
« 575-like » (574 + 0.1 a P) had dropped the hit pay and replaced the virtual shell.

| cell, λ-return, all episodes, s9 / s19 / s36 / s56 | run 570 | 561 | 574 | 575 |
|---|---|---|---|---|
| fire 20° or more off | +1.3 / +1.7 / −0.6 / +2.1 | +1.3 / +1.7 / −0.6 / +2.1 | −3.9 / −6.4 / −5.0 / −2.8 | −2.8 / −4.5 / −4.1 / −1.8 |
| fire at an empty centre | −0.5 / −0.6 / −1.2 / +0.4 | same | −2.8 / −3.0 / −1.6 / −0.7 | −2.7 / −2.7 / −1.7 / −0.4 |
| fire at a decor shape | +0.8 / +1.7 / −0.5 / +1.9 | same | +0.1 / +1.2 / −0.9 / +0.9 | +0.2 / +1.3 / −1.0 / +1.0 |
| fire aligned < 100 m | +2.8 / +0.7 / +3.8 / +0.3 | +2.8 / +0.7 / +3.9 / +0.3 | +0.8 / −2.6 / +1.2 / −1.1 | +1.7 / −1.3 / +2.4 / −0.7 |

Game reserve (dry at 30 s): 574 s20 0.04 < 570 (0.40–0.51 side 1000) < 575 s11 0.65; 561 s21 0.28 < 557 0.57.
Cells: 574 ✓ most charged; 575 charged, 570 not ⟹ 575 ranked above 570 ✗; 561 = 570 to the decimal ⟹ 561 / 557 not
separable ✗. 561's gain over 557 in game did not pass through the credit of the trigger. Confounds: 574 / 575 trained
under a cubic command (574 also with an aim potential not replayed here), 561 under the refill era (empty-reserve
penalty and respawn not replayable); 575's virtual shell sees an enemy in sight on 0.97–1.00 of the decisions (terrain
only, decor not modelled). `ev=abdbde2a,bff34760 on=reward,probe`
