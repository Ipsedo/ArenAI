---
name: analyze-run
description: A training run (outputs/train_NNN_*) or its metrics.csv must be read — where the run stands, what happened in it, or any question answered from its CSV columns (a turn, a break, a trend). « analyse 504 », « où en est le run », « regarde le CSV de train_503 », « qu'est-ce qui s'est passé dans ce run », « fire commence à descendre », « ça correspond à quand les alpha… », « regarde à la fin ».
---

# Run analysis

## Doctrine

- Only the game judges: the CSV holds train-rule indicators; « bon / meilleur en jeu » belongs to
  skill `game-match`.
- Establish facts, expose options; the developer decides.
- A run is read against its own code: the effective commit, not the working tree.
- All columns are read together; a signal or a co-movement is a lead, a cause goes through
  `rl-hypothesis`.
- Every number carries its index and D.

Vocabulary, noise floor, reading discipline: `.claude/skills/rl-hypothesis/method.md`.

## Input, output

Input: `outputs/train_NNN_<agent>/` or its number (`504`).
Output: `<kdir>/analysis.md`, `<run>/analysis_summary.json`, a short chat summary linking the file.
`<kdir>` = the run's folder of the archive, created and printed by
`.venv/bin/python .claude/skills/analyze-run/scripts/run_identity.py <run>` on the machine that
launched the run, ideally while it runs (the uncommitted diff is only capturable then).

## Numeric summary

From the repo root:

```shell
python3 .claude/skills/analyze-run/scripts/analyze_run.py <run> --json [--prev <reference_run>]
```

Stdlib only. Prints: dating (mtime of `config.json`; folders get reused), running/finished,
throughput in steps/h and tank-steps/h, commit at launch and commits during the run, config diff
and code diff **excluding comments/whitespace** against the previous run, D milestones and means
per D level (progress curriculum, `D` column) or bin openings and means per **frontier state**
(learning-progress curriculum, `p_bin_*` columns; frontier state = highest open bin), 10 index
slices, extremes, automatic signals.

## The run's code

1. **Effective commit.** Runs are often launched before the commit: the script flags commits
   ≤ 90 min after launch (and before the next run) as "may contain the run's code" and derives an
   estimated effective commit. Confirm it:
   - `config.json` values equal the defaults of `arenai_agent/src/agents/<agent>/*_hyperparams.h`
     at the effective commit (`git show <hash>:<path>`), except explicit CLI options;
   - `<kdir>/run.md` of the run and of its reference run: identity table (commit at launch,
     uncommitted diff, `launch.patch`), notes ("uncommitted", "relaunched", "binary of HH:MM"…).
     Note and git disagreeing is a finding: state it;
   - running run + dirty tree (`git status`): compare the binary mtime
     (`cmake-build-release/arenai_agent/arenai_agent_train` or `build/…`) to the launch date.
2. **Code at the effective commit** (`git show <hash>:<path>`) for everything `config.json` does
   not hold:
   - reward and shaping: `arenai_agent/src/core/train_environment.cpp`;
   - events, shell economy: `arenai_model/src/tank/jolt_enemy_tank.cpp`,
     `arenai_model/include/arenai_model/constants.h`, `shell_economy.h`;
   - σ, entropy, α: `arenai_agent/src/networks/constants.h`, `networks/misc.cpp`,
     `networks/entropy.cpp`, `agents/entropy_alphas.cpp`;
   - the agent's trainer (`agents/<agent>/*_trainer.cpp`), curriculum
     (`core/spawn_curriculum.cpp`), metric definitions (`MeanMetric("<name>", window, …)`
     constructors).
3. **What differs from the previous run**: the real diff of the files the script lists
   (`git diff <from> <to> -- <file>`), not commit messages. Name the change(s) under test.
   Several ⟹ **confounded**: say it, attribute nothing.

## CSV columns

One row every `30 / wanted_frequency` iterations; `index` = training-loop iterations = decisions
(period `action_repeat × wanted_frequency`, 0.1 s by default). Row `index = 0` is ignored.
`save_N` ≈ `N × save_every`. Columns change between runs: trust the actual header and, for an
unknown or suspicious column, its definition at the effective commit. **Game shell rule** = commit
`feat(agent): train under the game shell rule`.

| column | meaning |
|---|---|
| `r`, `r_hit`, `r_rcv`, `r_aim` | mean reward per tank-decision, very long window (4 × nb_tanks × max_episode_steps) ⟹ smoothed, lagging |
| `miss` | mean miss distance (m) of landed shells |
| `s` | lifetime (s) of dead tanks (CSV only from the game shell rule onward) |
| `ep` | episode duration (s), one sample per reset, 16-episode window (game shell rule onward) |
| `dry` | share of living tanks deciding with an empty reserve, 256-decision window (game shell rule onward) |
| `fire` | shots/s per living tank, 256-decision window; **blind to the dump** at episode start |
| `hit` | hits/shots per episode, 16-episode window (≠ the probe's hit/shell) |
| `kill` | kills per episode, 16-episode window |
| `side` | spawn side played this episode |
| `D` | upper bound of the progress curriculum (runs before the learning-progress curriculum only) |
| `p_bin_b` | learning-progress curriculum: probability of side bin $b$ (CSV only; bin edges $s_0 (s_1/s_0)^{b/K}$ from `feat(agent): use geometric spawn curriculum bins` onward, $s_0 + b(s_1-s_0)/K$ before); 0 = bin not open yet, the highest $b$ with $p > 0$ is the frontier (frontier rule from `--curriculum_plateau_window` onward); windows table |
| `π`, `v` | actor / critic losses |
| `ev` | explained variance **in-sample** (all minibatches of all epochs): more critic epochs inflate it |
| `Hc` | mean continuous entropy over dims (hides one saturated dim) |
| `Hd` | discrete entropy; fire masked outside armed states ⟹ ≈ H(zoom) |
| `clip`, `kl`, `skip` | clipped fraction, KL per rollout, fraction of minibatches skipped by `target_kl` |
| `alpha_*` | entropy temperature per action dimension (CSV only) |
| `ratio_gap`, `ratio_gap_open` | `ppo_liquid`, CSV only: mean $\lvert \rho - 1 \rvert$ over the first actor minibatch of the last update, before any optimizer step ($\rho$ = probability ratio of the policy to the one that acted). `ratio_gap`: rows outside the rollout's first chunk, 0 by construction. `ratio_gap_open`: rows of that chunk, not 0 by construction (its first row was acted before the previous update) |
| `adv_mean` | `ppo_liquid`, CSV only: mean advantage before normalisation over the live decisions of the last update's rollout, in scaled-reward units; the critic's mean bias (> 0: it under-estimates), which `ev` does not see; no certain value |

## Cross-reading

Every time the CSV is read, full analysis or ad hoc question. **Break** = a change of level or
slope of any column beyond its window sd.

1. Overview: `cd arenai_agent/python && ../../.venv/bin/python -m arenai_visualize_metrics
   <run>/metrics.csv -o <scratchpad>/m<NNN>.png` (≈ 2 s), then `Read` the PNG; list every break
   with its approximate index, per column (`alpha_*`, `Hc`, `Hd`, `kl`, `clip`, `skip` included).
2. Each break: `.venv/bin/python .claude/skills/analyze-run/scripts/cross_windows.py <run>
   --at <index>` (every column, mean ± sd per 15 k window); state which columns co-move, which
   lead, which stay flat.

## Interpreting

- Compare at **equal D**, not equal index. No `D` column (learning-progress curriculum) ⟹
  **equal frontier state** (the script's table, run once per compared run) and, for a per-episode
  column (`dry`, `side`), equal spawn bin of the row's `side`; a bin opening is the milestone.
- Noise floor: D milestone ±30k, reserve ×2; one isolated record proves nothing. Only
  code-imposed effects are structural.
- Throughput at different `nb_tanks`: compare in tank-steps or wall-clock.
- Regimes to recognise: KL regime (skip ↑, kl ≥ target), σ collapse (Hc ↓ < 0), weak critic
  (ev < 0.2; ev leads hit by 10–20k), trigger off (fire → 0, kill → 0), dump (invisible in the
  CSV: reward decomposition or probe), μ at the bounds, α off its floor.
- The CSV says nothing about trigger selectivity or the emptied reserve. The question needs it ⟹
  ask to run the probe (`probe-checkpoint`; launch gate, `CLAUDE.md` § Gates).
- Already measured, refused or ruled out on another run? Sub-agent `archivist`; options hold only
  levers it does not report refused, causes it does not report ruled out.

## Writing `<kdir>/analysis.md`

English, no filler, LaTeX for any formula:

1. **Header**: run, agent, launch → last row, running/finished, final index, throughput,
   effective commit (with confidence).
2. **What this run tests**: config + code diff vs the previous run, hypothesis (`run.md`),
   confounded changes, any typed imposition by the developer.
3. **CSV reading**: D milestones, trajectory by phase, key numbers at equal D against the
   reference runs named in `run.md`.
4. **Diagnosis**: mechanisms with their evidence; separate established / within noise /
   undecided.
5. **Options** (no decision), each with its fast evaluator, and **markers**: what to watch, at
   which D/index, which probe.

A newly established fact updates (or creates) `<kdir>/run.md` (« Established facts ») and the
run's line in `.claude/knowledge/INDEX.md`.

Rationale: φstrong-inference, φexperiment-memory, φcontext-economics
