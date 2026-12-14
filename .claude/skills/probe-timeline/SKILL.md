---
name: probe-timeline
description: The probes of one training run (<run>/probes/*.json) must be read across its successive saves — how a behaviour evolves from save to save. « analyse les sondes de 504 », « comment évolue la gâchette au fil des saves », « la sélectivité tient-elle de save_13 à save_27 ».
---

# Probe timeline of a run

## Doctrine

- Establish facts, expose options; the developer decides.
- One curve holds only comparable probes: same side, same mode, same episode count, equivalent
  inference code.
- Order of events is the causal evidence: name the axis that moves first.
- A mechanism is tied to the run's code: a code-imposed effect is structural, the rest is judged
  against the noise floor.

Vocabulary: `.claude/skills/rl-hypothesis/method.md`.

## Input, output

Input: a run (folder or number), optionally a subset of saves.
Output: `<kdir>/probes/timeline.md` (`<kdir>` = the run's folder of the archive, `analyze-run`)
+ a short chat summary.

## Prerequisites

- **Probes**: results of `probe-checkpoint` (`<run>/probes/save_K_side<S>.json`). A chronology
  needs at least two saves probed on the same side. Choose the saves that discriminate (at D
  changes, around a CSV peak or break, plus `save_0` as random reference) and ask to probe them
  (launch gate, `CLAUDE.md` § Gates; state the GPU cost).
- **CSV analysis**: `<kdir>/analysis.md`. Missing or older than the last row of `metrics.csv` ⟹
  `analyze-run` first. It provides the effective commit, what the run tests, the phases and
  regimes of the CSV.

## Tables

```shell
python3 .claude/skills/probe-timeline/scripts/probe_timeline.py <run> [--saves 5,9,13] [--half-width 15000]
```

Prints:
- the binaries used, with a warning when the chronology mixes binaries or contains a probe made
  despite an inference diff;
- one table per side and per mode (stochastic or deterministic, episode count), one row per
  save, with the `probe-checkpoint` metrics and their counts;
- the CSV metrics around each save's index: D, hit, kill, fire, ev, Hc, Hd, kl, skip and the
  highest α;
- the saves not probed.

## Reading

1. **Comparability.** The binary changed mid-chronology ⟹ read its diff (`probe-checkpoint`,
   binary check) before comparing saves across the change.
2. **Trajectory per axis**, kept separate:
   - trigger: ratio, p_al, p_off, level, deterministic mode;
   - shooting: hit/shell, share of aligned shots, enrichment;
   - dump: emptied reserve, % emptying, % disarmed;
   - aim: turret < 5°;
   - heads: σ, |μ|, saturation, zoom.

   Then the order between axes (e.g. the turret lets go before the trigger; μ saturation precedes
   the loss of aim).
3. **Cross with the CSV and the code.**
   - Does each probe change have a counterpart in the CSV (hit, kill, ev, Hc, α, skip) at the
     same index? Or is the CSV blind there (`fire` does not see the dump, `Hd` ≈ zoom)?
   - A change of D between two saves changes the difficulty: a drop on side 550 is no regression
     if D doubled. Read both sides.
   - Mechanisms to tie to: reward, economy, σ parametrisation, α, what the run tests per
     `analysis.md`.
4. **Noise.** Ratio unreliable under ~300 aligned-and-close decisions. 4 episodes per probe,
   n = 1 seed: require a trend over ≥ 3 saves, or a gap clearly beyond the variability between
   neighbouring saves. Markers of `run.md` (records, other runs) compare at the same D and side.
5. **Prior knowledge.** The run's own `run.md` and `analysis.md`; already measured or refused on
   another run? Sub-agent `archivist`; options hold only levers it does not report refused.
6. A cause or remedy drawn from the timeline follows `rl-hypothesis`.

## Writing `<kdir>/probes/timeline.md`

English:

1. **Run and code**: effective commit, what the run tests, probe binary(ies).
2. **Chronological table** of key metrics per side, with D and the CSV at the same index.
3. **Reading per axis**, with the order of events.
4. **Link with the CSV and the code**: mechanisms, with their evidence.
5. **Established / within noise / undecided.**
6. **Next**: saves to probe to decide, markers to watch.

A newly established fact updates `<kdir>/run.md`.

Rationale: φstrong-inference, φexperiment-memory, φcontext-economics
