---
name: rl-hypothesis
description: A learning problem of the agent, a cause to find, an idea of a fix to test — the agent does not aim, wastes its shells, a metric is flat, a regression after a peak. « pourquoi il n'apprend pas », « quel est le vrai problème », « quelle piste », « comment vérifier que X marche », « teste mon idée », « et si on… », « je sèche », « des idées », « propose des solutions », and before any change to reward, network, loss, input, credit signal, action space, curriculum or hyperparameter.
---

# Hypothesis, refuting test, the game judges

## Doctrine

- Every claim is a hypothesis; it is worth the measurement that could refute it.
- Several rival hypotheses, and the test whose outcome differs between them (Chamberlin, Platt).
- The cheapest loop that can refute goes first.
- A remedy removes the cause: pushed to its limit, the symptom vanishes.
- One variable against a clean reference.
- Only the game judges.
- The developer chooses the solution and states it; Claude holds its test. "Refuted" and
  "nothing found" are results, said first.

Vocabulary, loops, instruments, reading discipline: `method.md`, beside this file, read first.

## Finding the cause

1. **Pin the symptom**: numbers, index, D, the random floor at that D, the reference run at equal
   D. The latest facts come from `analyze-run`, `probe-checkpoint`, `probe-timeline`, their written
   outputs when up to date. Every symptom recorded on the agent is listed, not the one at hand
   alone.
2. **Ask the archivist**, per symptom: where it was already seen, what was measured on it, what
   was varied without moving it. A symptom present on several runs is a circle to name before any
   measurement: what was removed and never restored, which runs varied only what was left.
3. **Rival causes**: agent `cause-scout` once per class of explanation, in one message, none
   told of the others, each given the pinned symptoms, the archivist's answers and the run's
   code and exports to read: an implementation bug; a measurement artefact (metric, code/binary
   mismatch); what the world gives the agent to live (births, encounters, curriculum, the
   economy of the reward at the random floor); the learning signal (reward, credit, horizon);
   what the agent can perceive and do; the optimisation (step, entropy, representation). Chains
   that no measurement separates are one. One table, opened on the count, classes → chains →
   distinct causes: each candidate chain, the recorded symptoms it reaches, and the measurement
   whose outcome differs from its rivals', at the cheapest loop that can run it (`method.md`).
   A cause that reaches every symptom outranks one cause per symptom.
4. **Free loops first**: every test a free loop can run, in the same turn as the table, the
   rivals side by side. A launch or a training is put to the developer once they have run.
5. **Budget**, in chat before the first launch: every launch the plan needs, summed, with its
   clock end time; the verdict that ends the investigation and the budget after which it stops
   undecided; per evaluator, the predicted effect against the standard error of the planned n —
   an evaluator whose predicted effect is under 2 standard errors is resized or replaced.
6. **Run the launches**, cheapest loop first. The known answer of a new or patched instrument
   (`method.md`), on a short case (`save_0` as random reference, a synthetic input, an all-oracle
   episode), is the first item of the launch question, with « stop if not met ». A probe shares the
   GPU with a running training: background, cost stated.
7. **Report**: per candidate, established / within noise / undecided, with counts. A refuted
   candidate leaves the next ones standing. A chain ends on a piece of the code or of the
   formulation, taken apart: each of its parts at its limit value (`method.md`) on the exports at
   hand, one table of what each carries of the symptom. A chain that stops on a measured quantity
   is asked its next why. Until a chain ends so, every link measured, the report ends on the next
   measurement of the problem.

## Testing a remedy

The remedy is the developer's: their idea, or one they picked and reworded, from `idea-scout` or
from an idea of Claude's dug by `idea-digger`. Claude carries it as stated.

1. **Ask the archivist** whether it, or something close, was tried: conditions, result, why it was
   dropped, whether that evidence still holds in the current code.
2. **State it whole**: the full formula or structure after the change, what it replaces, what it
   removes. A piece that touches the formulation is drawn where it plugs in, with its gradient
   path. Its soundness check (`method.md`) comes with it: a flaw is the first line of the answer.
3. **Removal test** (`method.md`), on every recorded symptom and every population where each is
   observed: limit value, proposed value. One table. Its launches follow steps 5 and 6 of
   § Finding the cause.
4. **Verdict first.** Passed: the gates below. Failed: « ne supprime pas la cause », with the
   failing cells and what remains at the limit; a remedy that failed is reported, not offered as
   an option of a question. The developer decides what comes next.

| situation | gate |
|---|---|
| the remedy changes the formulation | formulation gate: the detail first, one question per piece |
| it changes a default, an option, a hyperparameter default | behaviour gate |
| it changes a shared surface | skill `design-gate` |
| only a training can decide a remedy that passed its removal test | training gate |
| an outcome of the test fits two causes with different next actions | confound gate; a typed imposition is recorded in the run's `analysis.md` with the attribution lost |

## Ideas on command

The developer asks for ideas (« je sèche », « des idées », « propose des solutions »). What is
owed depends on where the cause search stands:
- a chain ended on a piece, or the developer names the piece: a redesign round on that piece,
  whole as the code holds it;
- neither: rival causes. The answer opens on « aucune cause établie », then § Finding the cause
  runs on every recorded symptom.

A redesign round:

1. **Ask the archivist** for the facts measured on the symptoms' mechanism (about the agent and
   the world, never about a design), for the saves where the wanted behaviour was learned (from
   which index, in which world, what the agent did before), and for the developer's principles:
   every standing refusal of principle on the agent's formulation.
2. **One brief**: the piece, named by what it is for in the game; the objective in the game (the
   developer's criteria); every recorded symptom in the game's words; those facts, established
   and refuted, each with its figure; those saves; those principles, each in its row's words;
   the rules of the world (actions, sensors, episode, economy, and the current solution outside
   the piece). It holds neither the current form of the piece, nor the remedies tried, nor the
   developer's belief about the cause: that belief is a hypothesis of its own, tested beside
   the candidates.
3. **Five scouts, one message**: agent `idea-scout` five times in parallel on that brief, none
   told of the others, each given one practitioner's viewpoint: a control engineer, an animal
   trainer, a programmer of scripted game bots, a roboticist moving from simulation to the real
   machine, an instructor who builds drills. The developer may name others.
4. **Pool**: candidates that no measurement separates are one. The mechanisms are laid on the
   dimensions on which they differ, the cells left empty named (Zwicky).
5. **Check each**: agent `design-checker` receives the scouts' reports whole and unedited, and
   reads the code of the piece and the exports: per candidate, its soundness check
   (`method.md`), its mechanism walked step by step until it works or breaks, the recorded facts
   it contradicts, and an answer to each doubt its scout wrote. One with an uncorrected flaw
   stops there: one line, the flaw, in the checker's words. The others go to the archivist. One
   under a standing refusal of the developer, or at its edge, stops there: the developer gets
   one line, what the candidate is in the refusal's words, and nothing of it is replayed, drawn
   or offered; the developer alone re-opens a refusal. The others go to their removal test
   (`method.md`) on recorded exports when a script under 1 min can run it.
6. **Second tour**, once, when fewer than two candidates stand: agent `idea-scout` again in one
   message, one scout per empty cell, five at most, each given the brief, a viewpoint and that
   cell as the place to design in. Its candidates are pooled and checked like the first.
7. **Show**: each of them drawn as a proposal (rule `answers`), then one table for all, opened
   on the count, scouts → candidates → distinct mechanisms → standing: the precedent of each,
   the condition of the brief it lifts, what the archivist found and its removal test (failing
   cells, passed, or not run). The developer picks, and says it in their own words: that
   statement is the remedy to test.
8. **Record**: the round's note (`comparisons/<date>_ideas-<piece>.md`) closes on one table,
   one row per candidate:
   | viewpoint | mechanism | stopped at | picked | run | game |
   `stopped at`: the flaw, the refusal, the archive, the removal test, or « standing »; `run`
   and `game` are filled when they come, `game` with « validated » or « rejected ».
   `scripts/idea_rounds.py` counts the notes: rounds → candidates → standing → picked → trained
   → validated by a game match, per viewpoint.

## After the answer

- Build the validated pieces, and those only.
- Before a tactical training: the tree differs from the reference by the tested variable only
  (`git diff <reference effective commit> -- arenai_agent arenai_model arenai_core`); name the
  checkpoints and indices where the decision rule will be read.
- When the run has data: `analyze-run`, `probe-checkpoint`, `game-match`; apply the decision rule
  as written beforehand; the verdict, refutation included, goes into the run's folder with its
  evidence tag (skill `knowledge-audit`).

Rationale: φstrong-inference, φsystems-of-compensations, φtransmission-belt, φexperiment-memory
