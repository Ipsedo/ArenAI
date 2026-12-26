# Idea round on the whole solution, precedents read (2026-12-26)

Asked by the developer for `.claude/plans/2026-12-25_one-solution-per-game-problem.md`, all five problems in the brief.
Agent `idea-scout` with web access, blind to the current form; then soundness check, agent `archivist`, reading on
recorded exports. Nothing trained, nothing launched.

## Verdict

No design passes. The premise that the plan's cause for the emptied reserve is established does not hold either: « learned
one decision at a time » is true of the code, no reading isolates it as the root.

| candidate | soundness | archive | outcome |
|---|---|---|---|
| each tank's life its own episode, ended by death or by its last shell missing (−1 both), a fresh tank entering at once | sound; surrogate return | holds the death at an empty reserve (585, refuted) and a gun not born laid, against the kept row 2026-12-25; mid-match entry close to « no teleport » (2026-12-01). Replacing dead tanks: never tried | stopped on those rows, the developer's to re-open. Own risk: at −1 per 10 shells a shot pays from about 0.15 hit per shell (hit pay 0.42–0.49), an untrained tank with its gun north lands 0.010 (588 save_0, side 550) |
| starting reserve drawn in 1–10, low values more likely, gun not born laid | sound | close: 589 (reserves 1–19 with a button born at 0.1); drawn reserves were never read apart | fails its own prediction, below |
| four networks in shared matches, the worst replaced by a varied copy of the best | sound, each network on its own play | never tried; « rival lineages » of `2026-12-26_ideas-reserve.md` plus varied settings; varying the entropy target is near rows 2026-09-01 and 2026-11-22 | not testable on exports, no binary plays two checkpoints together; about 11 selection rounds in 3 days by the scout's estimate |

## Reading: pay of an off-target shot by shells left

`fire_minus_hold` of `fire_vs_hold.py`, gun 20° or more off, split by shells left; fire − hold ± se over episodes. Known
answers on every cell: redrawn shots within ± 0.031 of zero, a planted −0.1 read at −0.085 to −0.129.
Prediction: effect over spread at least 3 times larger on the last shells.

| export | 1–2 shells | 3–7 | 8 or more |
|---|---|---|---|
| 588 save_0, side 550 / 1000 | +0.018 ± 0.012 / −0.021 ± 0.009 | +0.001 ± 0.008 / +0.012 ± 0.008 | +0.020 ± 0.015 / +0.011 ± 0.013 |
| 588 save_5, side 550 / 1000 | +0.075 ± 0.054 / −0.008 ± 0.036 | +0.018 ± 0.043 / −0.029 ± 0.038 | −0.031 ± 0.091 / −0.057 ± 0.053 |
| 591 save_5, side 350 | −0.020 ± 0.042 | −0.087 ± 0.047 | −0.015 ± 0.074 |
| 591 save_8, side 350 | +0.011 ± 0.048 | −0.081 ± 0.049 | −0.249 ± 0.073 |
| 591 save_11, side 350 | −0.070 ± 0.112 | −0.022 ± 0.056 | −0.144 ± 0.066 |

Not met: where a cost shows (591 saves 8 and 11) it is on the full reserve. Scope: every tank starts at 10, so 1–2 shells
come after a salvo, not at the start of a match.

## Precedents

- PPO on Doom « Defend the Center » (26 bullets, monsters that keep coming): 21.6 of 25 at 0.12 M decisions, no price on a
  bullet; holding fire is inferred from the score. Far simpler task. Scale does not close the emptied reserve.
  https://vizdoom.farama.org/environments/default/
- Full arena combat from pixels: F1 (about 384 M samples, small map first), Sample Factory (about 1.25 G decisions per
  agent). Longest run here, 570: 2.0 M steps × 32 tanks = 64 M tank-decisions.
  https://ar5iv.labs.arxiv.org/html/2006.11751
- An ammunition penalty: small, keeps firing; large, never fires. https://ar5iv.labs.arxiv.org/html/1609.05521

`ev=9dbe206e on=reward,episode,action,curriculum,probe`
