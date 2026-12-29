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

## Open

- **Group 6**, the posture « the developer holds the concept; Claude carries it »: keep or
  loosen, one question of its own, neither assumed. It sits in `CLAUDE.md` (« Belt, not gear »),
  `.claude/philosophy/transmission-belt.md` (§ Why solution ideas come from the developer, and
  the row « on the developer's command only »), `rl-hypothesis/SKILL.md` (last doctrine line,
  opening of § Testing a remedy). The research of 2026-12-28 counts it among three structural
  causes of weak ideation, and says none of the mechanisms landed needs it loosened. The question
  carries what each answer changes in those files.
- **Group 7**, ideas that come from observation; the developer brought it in, nothing is
  drafted. Three pieces, each decided by them:
  - a standing dashboard of healthy training-signal shapes. It adds training metrics (behaviour
    gate; in C++, skill `design-gate`). The research's list: relative entropy per head; KL between
    the collecting and the learned policy; residual variance of the value; correlation of the
    value with the final reward at the last and the last-but-one step; mean advantage; probability
    ratio at the first minibatch of the first epoch and clipped fraction; min / max episode return
    and episode length; resets per time step; value trace over one episode; pre-activation norm,
    feature rank, dead units. What the CSV already holds is read first;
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
  `~/.claude/projects/-home-samuel-CLionProjects-ArenAI/research/harness-ideation-2026-12-28/report.md`.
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

1. ▶ **Group 6**: the question, then the files as answered, commit asked.
2. **Group 7**: piece by piece, each through its gate, commits asked.
3. **Close**: report against the goal; the commit that completes the work deletes this file.
