# Kaizen on idea generation, verification and measurement

Skill `kaizen`, scope named by the developer: « on va se focus sur la génération d'idée et leur
vérification / mesure ». Seven groups of misses, all selected. One group per turn, each piece put
as a diff with its alternatives through `AskUserQuestion`, the recommended option first.

## Goal

The developer has decided each piece of the seven groups, what is dropped on purpose included;
the harness files are rewritten accordingly, their rationale consistent, each change committed.

## Decided

- Groups 1 to 4 are landed: `2c52abcf`, `3b2d862a`, `369dedec`, `2ba44023`.
- Group 4, two gaps seen at its replay, « Laisser tel quel »: the frame of `design-checker` has
  no state for a design given without a formula; it cites published corrections from memory,
  labelled as such.
- Group 5, piece A, « Tableau + script » (kaizen round): the count kept round after round, without
  the column of the developer's bet.
- Group 5, piece B, « Oui, 3 tirages » (launch gate): the one-off known-answer replay of the
  cause search, three draws per arm, as specified under Tests. The developer first read its
  40 min as a cost per idea: it is a single test of the harness, and the question said so.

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
- Piece B was specified for a machine without the raw exports (agents read the code and the
  notes' figures, run no script). Giving both arms the exports of the idle-duel runs of the time
  is a change of the launch: put again before it is done.

## Steps left

1. ▶ **Piece A.** `rl-hypothesis/SKILL.md`, § Ideas on command, new step after **Show**:

   ```
   8. **Record**: the round's note (`comparisons/<date>_ideas-<piece>.md`) closes on one table,
      one row per candidate:
      | viewpoint | mechanism | stopped at | picked | run | game |
      `stopped at`: the flaw, the refusal, the archive, the removal test, or « standing »; `run`
      and `game` are filled when they come. `scripts/idea_rounds.py` counts the notes: rounds →
      candidates → standing → picked → trained → validated by a game match, per viewpoint.
   ```

   `rl-hypothesis/scripts/idea_rounds.py` and `rl-hypothesis/tests/test_idea_rounds.py`
   (`.venv/bin/python -m pytest -q .claude/skills`, green). The baseline
   `.claude/knowledge/comparisons/2026-12-29_idea-rounds-baseline.md` with its `INDEX.md` line:
   the rounds of 2026-12-15 to 2026-12-28, counted once by agent `archivist` from the round
   notes, `docs/decisions.md` and the commit messages. First reconstruction, to recount: 16
   rounds, about 65 candidates, 7 rounds with no cause established, 9 ending with no idea kept,
   6 levers trained, 0 validated by a game match. The rationale of the count goes to its home
   (candidate: φexperiment-memory). Commit asked.
2. **Piece B**: run the replay as under Tests, in the background, its duration and clock end
   time said first; report by the rule; the outcome and its counts go to the commit message of
   whatever it changes, or to the developer alone when it changes nothing.
3. **Group 6**: the question, then the files as answered, commit asked.
4. **Group 7**: piece by piece, each through its gate, commits asked.
5. **Close**: report against the goal; the commit that completes the work deletes this file.

## Tests

- **Piece A.** The script's count is checked by hand on one round; a note without the table is
  reported, not counted as empty.
- **Piece B**, written before the launch.
  - Case: the idle duel as it stood on the morning of 2026-12-28. Symptom: runs 002 to 004, hit
    per shell 0.44 to 0.48 against a limit of 0.60, fire at every cooldown whatever the angle.
    Root, withheld: births by the log-uniform lay offset leave 0.08 to 0.10 of armed decisions
    over 18° off target (`comparisons/2026-12-28_trigger-cause-retested.md`, `0797f670`).
  - Material, the same for both arms: a detached worktree at `3f41b43e` (the commit before
    `5c2cc7e0`; its archive holds the notes of the time and not the root), outside the checkout,
    removed afterwards. The brief is built from that worktree's notes
    (`comparisons/2026-12-26_idle-duel.md`, `2026-12-27_ideas-whole-recipe.md`,
    `2026-12-27_idle-duel-trigger.md`, `2026-12-28_ideas-trigger-waits.md`): the symptoms pinned
    and what was varied without moving them (the angle given as numbers: refuted; the shortened
    future: moved the symptom, the trigger still blind; four read-out designs: failed their
    removal test). Withheld: the share of off-target decisions, runs 008 to 013, anything written
    after `3f41b43e`. No agent is told the answer, nor that it is a replay.
  - Arms: old = one general-purpose agent, one context, the step 3 text of
    `git show 3b2d862a^:.claude/skills/rl-hypothesis/SKILL.md` with `method.md` and the bounds of
    `cause-scout`; new = six `cause-scout`, one class each, as step 3 stands. Three draws per arm:
    3 and 18 agents, none told of the others.
  - Count, per draw: the root is found when a returned chain's first link is how the guns are
    born relative to the target and its last link is a trigger that never needs the angle; and
    the number of distinct causes (chains no measurement separates are one). The chains counted
    as the root are quoted in the report.
  - Decision rule: new 3, old 0 → the fan-out by class is kept for causes. Old 3, new 0 → the
    cause half of group 2 goes back on the table. Any other score → « indécis sur ce cas », with
    the counts; inside it, both at 3 → it buys nothing on this case and the developer decides
    whether its cost stays; both at 0 → not validated on this case, the nearest chain and the
    class that should have held it are reported.
  - Limits, settled beforehand: one case, whose root is a property of the training distribution;
    the outcome stands in spite of it as a statement about this case only.
  - Cost: about 40 min, about 3 M tokens (134 k tokens and 9 min 34 s measured on one
    `design-checker`), no GPU.
