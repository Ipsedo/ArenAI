---
name: rl-hypothesis
description: Mandatory method before proposing any cause or remedy for a learning problem of the ArenAI agents (PPO, PPO liquid, PPG, SAC) — the agent does not aim, trigger not selective, hit flat, entropy collapse, critic blind, curriculum stuck, regression after a peak. Turns the idea into a refutable hypothesis with a fast evaluator (probe, offline analysis, gradient/representation probe, oracle), runs that evaluator once the developer authorised its launch (CLAUDE.md G7), and applies the gates for tactical trainings and confounded changes. Use for « pourquoi il n'apprend pas », « qu'est-ce qu'on essaie », « propose une solution », « quelle piste », « comment vérifier que X marche », and before suggesting any change to reward, network, loss, input, credit signal or hyperparameter.
---

# RL hypothesis → evaluator → remedy

Method: read `docs/rl_method.md` in full first. It defines symptom / cause / remedy / evaluator /
fast evaluator / tactical training / confound / noise floor / random floor and the invariants
M1–M6. This skill is the operational sequence.

## 1. Pin the symptom

- Latest facts on the run: `analyze-run` (CSV), `probe-timeline` or `probe-checkpoint` if probes
  exist. Use their written outputs if up to date.
- State the symptom with numbers, index, D, the random floor at that D and the reference run at
  equal D. Rule out artefacts first (window lag, in-sample `ev`, `fire` blind to the dump, `Hd`
  ≈ H(zoom), a column redefined between commits).

## 2. Load prior knowledge

`docs/decisions.md` (refused / lifted levers) + `.claude/knowledge/INDEX.md` + the notes of the run lineage. Extract
three lists and keep them in view: **refused levers**, **causes ruled out**, **intended designs**.
None of them is re-proposed without new evidence, and the evidence is then stated first.
Before an entry of these lists binds: skill `knowledge-audit` § « In `rl-hypothesis` step 2 »
(stale evidence check).

**Run lineage** = every run from the current one back to the last change of the piece under suspicion, not the
current run alone. Its notes are loaded by query, not by guess (2026-12-13, « on tourne en rond serieux... »: a
session concluded from run 573's notes alone, announced a cause, then re-measured three readings already written
on the same export in 571 `matches/save_48_dump_root_cause.md` and 570 `probes/save_36_far_cause.md`):
- per symptom, `kb_query.py <its words> --files` (skill `knowledge-audit` § Navigate), then read every
  `*root_cause*` / `*_cause*` / timeline note of the lineage it lists, last chain section first;
- **the circle, named unasked** as soon as the symptom is recorded on ≥ 2 runs, in the first answer and before any
  measurement: what was removed and never restored, which runs varied only what was left, and the measurement that
  moved in none of them. « on tourne en rond » from the developer means this was skipped: name it before anything else.

## 3. Candidate causes and the discriminating measurement

List candidates (bug, artefact, code/binary mismatch, curriculum, reward economy at the random
floor, credit horizon, exploration, optimisation budget, representation…). For each, the
measurement whose outcome differs from its competitors'. Pick by eliminations per unit of cost.
Instruments: `docs/rl_method.md` §Procedure 4.

**Never one hypothesis** (developer, 2026-12-14, after a single lead was tested and reported:
« t'as testé qu'une seule hypothèse […] Tu crois qu'Einstein a pondu la relativité du premier
coup ? »). Before the first evaluator: a table of ≥ 5 candidates, each with the symptoms it would
reach and its evaluator; then run, in the same turn, **every** candidate whose evaluator is free
(existing exports, < 1 min), and report them side by side. A refuted candidate is followed by the
next ones, never by a stop.

**Redesign means replace, not add** (developer, 2026-12-14: « pourquoi n'as-tu encore une fois pas
cherché à faire une refonte du reward. J'en ai ras le cul de ton biais d'additivité, ça règle pas
les soucis de rajouter des choses »). When the developer asks to redesign a piece (reward, action,
episode…), every candidate is a **whole replacement** derived from the game's objective (the
developer's game criteria, `docs/rl_method.md` « Game outcome »), stated as its full formula; at
least half the candidates remove terms. « current + a term » is not a redesign candidate.

**Investigation budget** (developer, 2026-12-12, after a day of eight G7 launches on one link with
no verdict: « je pensais qu'on allait vite être fixé », « trouve un moyen réaliste au niveau du
temps de trancher »). Before the first launch of an investigation, in chat, one block:
- **total cost**: every launch the plan needs, summed, wall-clock and end time — not launch by
  launch;
- **stopping point**: the verdict that ends it, and the budget after which it stops undecided;
  no launch beyond it without a new request typed by the developer;
- **power**: per evaluator, predicted effect vs the se of the planned n (from an existing export
  or a timed slice). Predicted effect < 2 se ⟹ not launched: resize it or find another evaluator;
  a null from an underpowered test is never reported as evidence.
- **analytic first**: before any probe, try computing the quantity from tensors already exported
  (a linear head, the advantage, a critic value: its exact gradient or step is algebra on the
  export, seconds, no launch). 2026-12-12: the step of the linear μ head on `--features`
  exports (2 s) decided what a day of gradient probes had not.

## 4. Run the fast evaluators — launch through G7

Before any reading, new or re-run: `kb_query.py <quantity> <run or export>`; a hit on the same quantity and
population ⟹ cite it instead of measuring, or state which premise or population differs.

Free: writing new analysis scripts over existing exports, adding a probe export or a new probe
executable, reading existing CSV and exports with a script under 1 min. Gated by `CLAUDE.md` G7
(`AskUserQuestion` first, with duration and clock end time): launching `arenai_agent_probe` /
`arenai_agent_sigma_gradients` / `arenai_agent_match`, an offline bench, a script over 1 min,
building the binary a probe needs (worktree at the run's effective commit when the inference
code differs). Exhaust the free readings before asking.

Constraints:
- no shared surface touched (else `design-gate`), nothing a training reads;
- a probe shares the GPU with a running training — launch in background, state the cost;
- new measurement code lives with the probes (`arenai_agent/probe/`) or with the skills' scripts
  (`.claude/skills/*/scripts/`), never inside trainer or environment classes (usage leak);
- **known-answer run first**: a new or patched instrument (probe option, export, oracle, gate,
  analysis script) gets no full-size run before one short run on a case whose answer is known
  (`save_0` = random reference, a synthetic input, an all-oracle episode, a placebo) has returned
  that answer. When it needs a launch, the known-answer run is the first item of the same G7
  question — its duration, the expected answer, « stop if not met » — and the full-size runs
  start only once it passed (2026-12-12: 16 episodes lost to a ray cast starting inside the
  tank's own barrel, caught afterwards by a 36 s all-oracle episode);
- report the verdict whatever it is: established / within noise / undecided, with counts.

## 5. Propose

Chat, French, conclusion first (shape in `docs/rl_method.md` §Output). Each proposal carries its
fast evaluator in full: metric, population, prediction if true, prediction if false, noise
floor, cost, and the result when already run. No evaluator ⟹ not a proposal; say what is
missing.

Form: the mechanism as LaTeX formulas (objective, estimator, gradient, expected value — symbols
defined once), the structure as a diagram (plug-in point, gradient flow and detach points,
causal chain). The same form applies to the technical detail that precedes a formulation
question.

**Removal check before any option** (developer, 2026-12-14, « on dirait que tu m'as encore chié
dessus avec un coup de pansement non ? », after two reward terms were put as « Recommandé » options
while each paid its gesture in one band and one phase only): before writing an `AskUserQuestion`
that offers a remedy, write its removal-test row — every recorded symptom × every population where
it is observed, limit value and proposed value. Any cell not passed ⟹ the piece is a patch: no
option, no « Recommandé », report it as « levier écarté » with the failing cells.

Then the gates, each one explicit:

| situation | gate |
|---|---|
| remedy changes the problem formulation (network, head, loss, credit/advantage, input, reward, action space, curriculum rule) | technical detail first, then `AskUserQuestion`, **one question per piece** |
| remedy changes a default, an option, a hyperparameter default | `AskUserQuestion` |
| remedy changes a shared surface | `design-gate` |
| the remedy failed the removal test (`docs/rl_method.md` M6) | **no question, no option**: report « levier écarté : ne supprime pas la cause » with the two readings; next step = measurement of what remains at the limit value |
| only a training can decide a remedy that passed the removal test | `AskUserQuestion` with hypothesis, variable under test, reference run, decision rule (metric @ D/index ⟹ confirmed / refuted / undecided), stopping point, cost |
| the test is not measurable (several changes at once, no clean reference, metric redefined, binary mismatch) | **no button**: explain in chat what is confounded and what cannot be concluded, give the isolating alternative and its cost, ask the developer to *type* that they impose it; proceed only on that typed imposition and record it in the run's `analysis.md` |

## 6. After the answer

- Implement only the validated pieces. A piece implied but not asked is not validated.
- Before a tactical training starts: confirm the tree differs from the reference by the tested
  variable only (`git diff <reference effective commit> -- arenai_agent arenai_model arenai_core`),
  and name the checkpoints/indices at which the decision rule will be read.
- When the run has data: `analyze-run` / `probe-checkpoint` / `compare-runs`, apply the decision
  rule as written beforehand, and record the verdict — including refutation — in the run note.
