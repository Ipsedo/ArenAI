# Kaizen on idea generation, verification and measurement

Skill `kaizen`, scope named by the developer: « on va se focus sur la génération d'idée et leur
vérification / mesure ». Seven groups of misses, all selected. One group per turn, each piece put
as a diff with its alternatives through `AskUserQuestion`, the recommended option first.

## Goal

The developer has decided each piece of the seven groups, what is dropped on purpose included;
the harness files are rewritten accordingly, their rationale consistent, each change committed.

## Decided

- Groups 1 to 4 are landed: `2c52abcf`, `3b2d862a`, `369dedec`, `2ba44023`. Piece A of group 5
  is landed in `feat(harness): count what the idea rounds yield`; its reference count is
  `.claude/knowledge/comparisons/2026-12-29_idea-rounds-baseline.md`.
- Group 5, piece B, « Le garder tel quel »: the fan-out of `cause-scout` by class stays for the
  cause search. Its known-answer replay on the idle duel scored 3 – 3 against one agent in one
  context, « indécis sur ce cas » by the rule written beforehand; counts and cost in the message
  of the commit that wrote this line.
- Group 4, two gaps seen at its replay, « Laisser tel quel »: the frame of `design-checker` has
  no state for a design given without a formula; it cites published corrections from memory,
  labelled as such.
- Group 6, « Garder la règle »: the posture « Belt, not gear » of `CLAUDE.md`, the row « on the
  developer's command only » of `.claude/philosophy/transmission-belt.md` and the lines of
  `rl-hypothesis/SKILL.md` that carry it stand; loosening them is dropped on purpose.
- Group 7, the standing dashboard of training-signal shapes, three answers:
  - form, « Le script l'affiche »: `analyze-run/scripts/analyze_run.py` prints each signal beside
    its normal band, read at every run analysis;
  - normal band, « Mesurée sur nos runs »: read on the runs the developer designates as
    references; nothing is taken from the literature;
  - signals added to the training CSV, the four families: update checks (probability ratio at
    the first minibatch of the first epoch, mean advantage, correlation of the value with the
    final reward at the last and the last-but-one step); entropy per action head; episodes
    (min / max return and length, resets per time step); network health (pre-activation norm,
    feature rank, dead units). The answer validates the principle: each family is a code change
    of its own, its definitions through the behaviour gate and skill `design-gate`.

  Of the research's list the training already writes `kl`, `ev` and, through the probe, the
  value trace (`value`); entropy as means only (`Hc`, `Hd`), the ratio as `clip` only, the
  episode as mean durations only (`ep`, `s`).

## Open

- The reference runs of the dashboard's normal band: which ones, the developer designates.
- **Group 7**, ideas that come from observation; the developer brought it in. Two pieces are
  left, nothing drafted, each decided by them:
  - a declared exploration mode without hypothesis: cheap looks, a note of salient facts,
    information per unit of time. It touches the doctrine of `rl-hypothesis` (« Every claim is a
    hypothesis ») and the posture « Falsify the premise »;
  - the catalogue of 23 PPO failure modes (signature, cheap test, standard remedy): entropy
    collapse, policy not learning, value scale, advantage computation, reward scale, horizon,
    partial observability, action saturation, hybrid heads, rare joint event, misleading shaping,
    curriculum forgetting, self-play non-stationarity, representation collapse, plasticity loss,
    long-run policy collapse, observation normalisation, recurrent state handling, action repeat,
    time limit as termination, oversized update, shared-trunk interference, small batch. The six
    classes of `cause-scout` already cover part of it; a loaded list of failures pulls toward
    them (φattractors).

  The research report (§ 3, § 6 rows 7 to 9, Annex A, sources per row) is on the machine
  `the-voyager`, outside the repo:
  `~/.claude/projects/-home-samuel-CLionProjects-ArenAI/research/harness-ideation-2026-12-28/report.md`;
  `ElMatador` does not hold it.
- Remarks of the earlier replays, never put to the developer: « whole as the code holds it »
  reads two ways (the scope of the piece, or the piece handed as coded); how many archivist calls
  per symptom; who maps a function the developer names to a piece of code; where the developer's
  belief about the cause is tested; the closing line of `idea-scout` needs two ideas while one
  or none is allowed. Group 3 was not replayed on its own.
- Remarks of the cause replay, never put to the developer: the classes of `cause-scout` overlap
  (the same chain came back from the world, the signal and the optimisation or the artefact
  scout); three scouts read outside their bounds and said so (`git log -3`, an unfiltered grep
  that printed archive lines), one ran an inline calculation under « no script ».

## Steps left

1. ▶ **Group 7, dashboard script**: the reference runs asked; `analyze_run.py` prints the band
   per signal; `analyze-run/SKILL.md` (§ Numeric summary, the line « Regimes to recognise »)
   reworked on it; `.venv/bin/python -m pytest -q .claude/skills` green; commit asked.
2. **Group 7, signals added to the CSV**: one family per change, in the order update checks,
   entropy per head, episodes, network health. Each: behaviour gate on the exact definitions,
   skill `design-gate`, skill `final-check`, the column table of `analyze-run/SKILL.md`, the
   dashboard script reading the new columns; commits asked.
3. **Group 7, exploration mode**, then **the catalogue of failure modes**: each through its gate,
   commits asked. The catalogue's rows (signature, cheap test, standard remedy) are not in this
   file.
4. **Close**: report against the goal; the commit that completes the work deletes this file.

## Tests

- Dashboard script: on each reference run, every signal prints inside its band; on a run the
  archive records as broken on one signal, that signal prints outside, the others inside.
- Each signal added to the CSV: its known answer at `save_0` or on a synthetic rollout, written
  in its behaviour gate before the code.
