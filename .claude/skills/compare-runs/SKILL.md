---
name: compare-runs
description: Several training runs (outputs/train_NNN_*) must be compared, or the effect of a change between runs read from their CSVs. « compare 502 503 504 », « 504 vs 502 », « est-ce que le changement X a servi », « lequel est le meilleur ».
---

# Run comparison

## Doctrine

- Only the game judges: the tables hold train-rule indicators; « bon / meilleur en jeu » belongs
  to skill `game-match`.
- A comparison is worth exactly what is known about what differs.
- One variable: more than one difference is a confound, the gap goes to none of them.
- Establish facts, expose options; the developer decides.
- Run by sub-agent `comparator` in a fresh context: the caller receives the verdict and the path
  of the written comparison; the working tables stay here.

Vocabulary (confound, noise floor, structural effect): `.claude/skills/rl-hypothesis/method.md`.

## Input, output

Input: two or more runs (folders or numbers), **reference first**, optionally the question asked
(« le SoftClamp a-t-il servi ? »).
Output: `.claude/knowledge/comparisons/<YYYY-MM-DD>_<n1>_vs_<n2>[_vs_…].md`.

## One up-to-date analysis per run

A run whose `<kdir>/analysis.md` is missing or older than the last row of `metrics.csv` (the
comparison script reports it) goes through `analyze-run` first. Then read every `analysis.md`:
they hold the confirmed effective commit, what each run tests, and known traps.

## Comparative tables

From the repo root:

```shell
python3 .claude/skills/compare-runs/scripts/compare_runs.py <ref> <run2> [<run3> …] [--step 100000] [--half-width 15000] [--columns hit,kill,ev,Hc]
```

Reuses `analyze-run/scripts/arenai_run.py`. Prints: state and throughput of each run, estimated
effective commit, differing `config.json` keys, code diff excluding comments between consecutive
runs (in the given order), missing CSV columns, D milestones, means **at equal D**, means at
equal index, peaks, signals, state of each `analysis.md`.

## Inventory of differences

For each pair:

- **config.json**: every differing key (nb_tanks, rollout, epochs, lr, entropy targets…);
- **code**: the real diff between effective commits (`git diff <a> <b> -- <file>`); reward,
  economy, σ/entropy, trainer, curriculum first;
- **outside git**: uncommitted code at launch, different binary, relaunched folder
  (`<kdir>/run.md` and `analysis.md` of each run);
- **metrics**: a column whose definition changed between the commits
  (`git log -S'"<name>"' <a>..<b>`) is not comparable as is — say it.

Attribution of a confounded gap needs the isolating control run: a tactical training (training
gate, `CLAUDE.md` § Gates).

## Comparing

- **Equal D first** (same curriculum stage), equal index second; tank-steps or wall-clock when
  `nb_tanks` differs. Stop at the D reached by the least advanced run; flag running runs.
- **Noise floor** (n = 1 seed per config): D milestone ±30k, emptied reserve ×2, hit/shell ±1
  point between identical configs. Require a gap held over several D levels or several saves. An
  identical D calendar is no proof of equivalence (seeded curriculum).
- **Structural vs noise**: an effect mechanically imposed by the code (σ never at the cap with a
  soft bound, α rising when Hc drops under target…) is established; a hit/kill level gap is
  established only beyond the noise floor.
- `ev` in-sample (inflated by more critic epochs), `fire` blind to the dump, `Hd` ≈ H(zoom): these
  columns do not compare as is across configs that change those mechanisms.
- Already measured or refused on a run outside the comparison? Sub-agent `archivist`; options
  hold only levers it does not report refused.
- The CSV cannot decide and a probe can ⟹ ask to run it (`probe-checkpoint` on the matching saves
  of each run, same side, same mode; launch gate, `CLAUDE.md` § Gates).

## Writing the comparison

English:

1. **Runs**: state, index/D reached, effective commit, throughput.
2. **Differences**: config, code (summary of the real diff), outside git, metrics; confounds.
3. **Table at equal D** of the metrics that answer the question (not every column).
4. **Trajectories**: D milestones, peaks, drifts (where and at which D each run breaks away); each
   break cross-read on every column (`analyze-run` § Cross-reading).
5. **Verdict** per question: established / within noise / undecided, with numbers.
6. **To decide**: what it would take (D to reach, probe, control run isolating one variable).

Rationale: φstrong-inference, φexperiment-memory, φcontext-economics
