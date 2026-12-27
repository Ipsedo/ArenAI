# Experimental method — vocabulary, instruments, reading

Reference of skill `rl-hypothesis` and of the instrument skills (`analyze-run`, `probe-checkpoint`,
`probe-timeline`, `game-match`, `compare-runs`).

## Vocabulary

- **Symptom**: an observed behaviour of a metric (CSV column, probe or match metric), with its
  index and D.
- **Cause**: a mechanism in the code or in the formulation that produces the symptom, named as a
  causal chain whose every link is measured. Until then it is a **lead** (« piste »), and the
  unmeasured link is named.
- **Hypothesis**: `cause ⟹ symptom`, stated so that a measurement can contradict it.
- **Evaluator**: the measurement that decides a hypothesis or a remedy: metric, population (which
  decisions, episodes, checkpoints), prediction if true, prediction if false, noise floor, cost.
- **Fast evaluator**: an evaluator that needs no training.
- **Remedy**: a change that removes the cause, established by the removal test. A change that only
  moves the symptom is a compensation (rule `compensation`).
- **Soundness check**: the change written into the learner's equations as the code holds them
  (sampling, log-probability of an action given everything already drawn, advantage, loss),
  before any measurement: does the update still follow the gradient of the return in the training
  environment, as much as it does today? An approximation the learner already makes does not
  count. A step that stops holding is a **flaw**, named with its published correction when one
  exists for this kind of action and keeps the change; the correction then belongs to the design.
  No probe outcome repairs a flaw.
- **Removal test**: the remedy's fast evaluator, read on every population where the symptom is
  observed inside the training distribution, beyond a noise floor written before the reading:
  1. at the **limit value** — the change pushed to its extreme ($\gamma = 1$, a coefficient at 0
     or $\infty$, the oracle version of the piece) — the symptom is gone;
  2. at the **proposed value**, wherever the evaluator can be computed there, the effect holds.

  The limit failing means the knob is not the cause: the cause is what remains at the limit, and
  the next step is its measurement.
- **Tactical training**: a training launched to decide a remedy, whatever its length (training
  gate).
- **Confound**: an outcome that fits two causes with different next actions (confound gate).
  Between compared conditions: two or more differences (several code changes, code and config,
  another binary, another `nb_tanks`, a redefined metric, uncommitted code, a reused run folder).
  Without a reference run: a piece held fixed (reward, training population, setting) that alone
  could give that outcome. The seed is the noise floor, not a cause.
- **Noise floor**: variability between identical configurations (one seed per run). Known orders:
  curriculum milestone D ±30k index, emptied reserve ×2, hit/shell ±1 point, a probe ratio
  unreliable under ~300 aligned-and-close decisions.
- **Random floor**: the metric of an untrained policy at the same D; the reference for "has it
  learned".
- **Structural effect**: imposed mechanically by the code, established by reading the code.
  Everything else must beat the noise floor.
- **Train rules**: the training and probe environment (`TrainTankEnvironment`) cuts episodes at
  `max_episode_steps` and when every living tank is dry with no shell in flight, samples actions,
  runs 32 tanks without a player.
- **Game rules**: the game (`DesktopGameEnvironment` + `GameSession`) has no time limit, acts
  deterministically, runs 16 tanks with the player's tank in the arena, `GAME_SHELL_ECONOMY`. Both
  rule sets keep a dry tank alive and targetable. Binaries before
  `feat(agent): train under the game shell rule` refilled a dry tank (`truncated` mid-episode): on
  those runs a count that includes actions after a refill does not exist in game, and the
  **first-life reading** (events before each tank's first empty reserve) is the one admissible
  approximation, labelled as such.
- **Game match**: the measurement under game rules, `arenai_agent_match` (skill `game-match`).
- **Game outcome**: a game-match metric of the developer's criteria, in their order: « trouve les
  ennemis », « reste dangereux longtemps », « touche le joueur », « touche et tue les autres
  tanks », « tenue visible ».
- **Game label**: the developer's verdict after playing a checkpoint, the ground truth, recorded
  in `.claude/knowledge/game_labels.md` the day it is given. The game-match reading must rank the
  labelled checkpoints as the developer did; a label it misranks means the instrument is wrong,
  and the instrument is fixed before any further verdict.
- **Indicator**: a gap on a train-rule metric (CSV `kill`/`hit`/`fire`, probe hits/tank-s,
  `tour<5°`, selectivity) or on an intermediate quantity (sign of $\mu$, a correlation, a
  corrector gain). Reported as « indicateur (règles d'entraînement), effet en jeu non mesuré ».

## The loops, cheapest first

```
 algebra on tensors already exported      seconds     free
 offline reading of existing CSV/exports  < 1 min     free
 probe on a checkpoint, offline bench     minutes     launch gate
 game match                               minutes     launch gate
 disposable smoke run (does it run)       minutes     free, scratchpad, never a result
 tactical training                        hours       training gate, the developer launches
 the developer playing                    —           the verdict
```

A hypothesis is sent to the cheapest loop whose outcome can refute it.

A measurement is worth the decision it can change (value of information, Howard):
- its rule names, before it runs, on each outcome, undecided included, the causes that give it and
  the next action, in terms of the game problem; the same action everywhere means it is not run;
- each clause, validity condition included, is first read on the exports at hand: one already met,
  or out of reach of the planned sample or of a run that has the symptom, decides nothing;
- a scope limit that could excuse an outcome afterwards (one checkpoint, a policy not retrained)
  is settled before the launch: the outcome stands in spite of it, or the test cannot decide;
- the rule is then applied as written: a reading found false is struck, the clauses left decide.

## Instruments

- behaviour by error bucket (aligned / off-axis, near / far), a global mean hides the mechanism;
- correlation of the action mean with the signed error, by bucket, the good sign stated;
- $\partial Q / \partial a$ or advantage sign agreement with the oracle direction;
- linear probe ($R^2$) of a geometric quantity on encoder features, `save_0` as reference;
- trigger selectivity (`p_al` / `p_off`), dump, emptied reserve;
- reward decomposition per event; expected value of one more shot at the random floor;
- exact step or gradient of a linear head, the advantage or a critic value, computed from
  exported tensors;
- oracle substitution at inference (one head replaced by the geometric answer), to bound what a
  perfect version of that piece yields;
- an intervention at inference (reset, clamp, ablation, weight swap) separates two causes named
  beforehand: announced as « diagnostic jetable, pas un remède », with the cause each outcome
  supports;
- trajectory across saves.

Measurement code lives with the probes (`arenai_agent/probe/`) or with the skills' scripts
(`.claude/skills/*/scripts/`), outside trainer and environment classes.

**Known answer.** A reading that is new, patched or put to a new question, a free script included,
proves itself before its figure is said or archived:
- a comparison returns, within its own spread, nothing where the effect is removed and the effect
  where it is imposed, through the whole reading: same exports, selection and grouping;
- what could fool it is named, and shown intact in the control: a control that breaks it too
  passes by construction;
- a count is checked by hand on one case.

The answers stand beside the figure; without them the figure is a lead.

## Reading discipline

- Compare at equal D first, equal index second; tank-steps or wall-clock when `nb_tanks`
  differs; within the D reached by the least advanced run.
- Aim and trigger are judged on hit/fire, selectivity and probe metrics, not on `r` across reward
  definitions.
- An effect holds over several D levels or ≥ 3 saves. An identical curriculum calendar between
  runs is the seed.
- The code that matters is the code of the run (effective commit, binary mtime).
- Every quantitative statement carries its index and D.
- Artefacts ruled out first: window lag, a column redefined between commits, an in-sample metric
  (`ev`), a masked dimension, `fire` blind to the dump, `Hd` ≈ H(zoom).
- **Cruise reading** (D at the final side: 1000, 1414 from the 2026-12-02 default), in this
  order: game outcomes from a game match; then, as indicators, hits/tank-s per distance band
  (probe, sides 550 and 1000) in first life, dump (emptied reserve: median, share emptying, share
  disarmed), hit/shell, trigger selectivity (`p_al` / `p_off`); CSV kill/hit, D, fire, Hc/σ to
  explain.
- A game-match result is a prediction of the developer's verdict, stated as such, against a
  reference checkpoint measured the same way, beyond the match-to-match noise. A game outcome
  worse than the reference (reserve emptied, disarmed share, player never hit) opens the report.

Rationale: φstrong-inference, φsystems-of-compensations
