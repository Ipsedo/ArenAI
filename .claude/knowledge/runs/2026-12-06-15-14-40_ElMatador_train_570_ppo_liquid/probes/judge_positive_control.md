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
