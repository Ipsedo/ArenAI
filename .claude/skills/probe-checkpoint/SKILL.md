---
name: probe-checkpoint
description: A checkpoint (outputs/train_NNN_*/save_K) must be measured under train rules with the probe (arenai_agent_probe) — trigger vs alignment, hit/shell, emptied reserve, turret, σ/μ; the standard fast evaluator of a hypothesis. « sonde save_9 de 504 », « lance la sonde sur ce checkpoint », « est-ce que la gâchette est sélective à save_12 ».
---

# Checkpoint probe

## Doctrine

- A fast evaluator under train rules: it establishes facts and exposes options; only the game
  judges (skill `game-match`).
- The binary is the instrument: the checkpoint is replayed by the code compiled into it.
- One isolated record establishes nothing: a number stands with its count, its noise floor and
  a marker at the same D and side.
- Prediction before reading; the verdict is stated, refutation included.

Vocabulary and reading discipline: `.claude/skills/rl-hypothesis/method.md`.

## Input, output

- In: `outputs/train_NNN_<agent>/save_K`, or a run + `--save K`; optionally spawn sides,
  episodes, deterministic mode. "Last save" ⟹ run + `--save last`, resolved at launch in numeric
  order (`ls` sorts `save_10` before `save_9`).
- Out: `<run>/probes/save_K_side<S>[_det][_shN].{csv,_shots.csv,log,json}`, `<kdir>/probes/save_K.md`,
  a chat summary.
- `<kdir>` = the run's folder in the archive `.claude/knowledge/`, printed by `.venv/bin/python
  .claude/skills/analyze-run/scripts/run_identity.py <run>`. Read that folder only; "measured
  before, on another run?" ⟹ sub-agent `archivist`.

## 1. Binary ↔ checkpoint

```shell
python3 .claude/skills/probe-checkpoint/scripts/probe_checkpoint.py <save> --check-only
```

Network, distributions, observation and environment (economy; refill of a dry tank before commit
`feat(agent): train under the game shell rule`) are the binary's, not the run's. The script
picks the most recent binary among `cmake-build-release/` and `build/` (`--binary` forces one),
dates it (mtime → commit) and prints:

- the checkpoint's σ/μ head (`actor_repr.txt`: `Clamp` vs `SoftClamp`, `mu` Linear vs
  Sequential…);
- the diff excluding comments between the run's effective commit and the binary's on the
  inference code, plus uncommitted changes older than the build.

On a diff the script refuses to launch. Read it:

- it changes the shape or the interpretation of a tensor (σ parametrisation, `mu` layer,
  observation size or order) ⟹ the probe is **wrong**, even when loading succeeds (`Clamp` /
  `SoftClamp` does). Build a binary at the run's commit (git worktree + skill `build`), or
  convert a *copy* of the checkpoint (`arenai_agent/python/convert_mu_linear.py`);
- it has no effect on inference (refactor, unchanged environment) ⟹ relaunch with `--force` and
  state it in the note.

## 2. Launch

```shell
python3 .claude/skills/probe-checkpoint/scripts/probe_checkpoint.py <save> [--sides 550,1000] [--episodes 4] [--deterministic]
```

- Launch gate (`CLAUDE.md` § Gates) for the probe and the build of its binary; a probe the
  developer asked for themself is already authorised.
- Defaults: sides 550 and 1000, 4 episodes, stochastic, `--cuda`. The shell economy
  (`min_initial_shells`, `max_initial_shells`, `shells_per_hit`, `max_shells`) is the run's
  `config.json`, not the probe's defaults; `--initial_shells N` gives every tank N shells
  (exports suffixed `_shN`).
- Duration to announce: ≈ 0.4 s of wall time per simulated second at 32 tanks with a training on
  the GPU (203 s for 538 s, 269 s for 743 s). Simulated seconds = episodes × the CSV `ep` around
  the save's index (rows of that side's spawn bin; a side beyond the open bins ⟹ bound by
  `max_episode_steps` × 0.1 s): episodes have no fixed length under the game shell rule.
- `run_in_background`, wait for the notification. The probe shares the GPU with any running
  training: say so in the report.
- `--analyze-only` re-analyses existing CSVs without relaunching.
- Run without `config.json`: the script stays the entry point. Give it `<V>/save_K`, `<V>` a run
  view in the scratchpad; exports land in the real `<run>/probes/`. `<V>/config.json` = the one
  of the nearest run of identical code, each differing value edited (state them in the note),
  then `touch -d "<launch of <kdir>>" <V>/config.json` (the script dates the run's code from
  that mtime); `<V>/metrics.csv`, `<V>/save_K`, `<V>/probes` = symlinks to the real run's.

## 3. Metrics

Armed decisions = `can_fire` and reserve > 0, step ≥ 10. One step = one decision =
`action_repeat × wanted_frequency` = 0.1 s by default.

| metric | meaning |
|---|---|
| `ratio`, `p_al`, `p_off` | armed p_fire aligned (< 5° **and** target < 40 m) / off-axis (≥ 20°): trigger **selectivity**. `ratio_angle_only` (< 5° alone) is in the JSON |
| `p_arm` | mean trigger level; flat vs angle = no selectivity |
| deterministic (p > 0.5) | what the game does in deterministic mode: a trigger under 0.5 everywhere is mute in game |
| `hit/sh`, `h<5°`, `shots<5°`, `enrich` | hits per landed shell (one shots row = one shell; shells landing on the same step share their group's hits equally), per shell fired aligned, share of aligned shots, enrichment (share of aligned shots / share of aligned decisions) |
| `empty_s`, `%emptied`, `%disarmed` | first empty reserve (median, s), share of tank-episodes that empty it, share of disarmed steps: the **dump** |
| `turret<5°` | share of decisions with the turret within 5° of a target: aim |
| `σx`, `σy`, `σ@ceil`, `|μ|cx`, `μsat` | median canon σ, share at the cap (≥ 0.69), median canon \|μ\|, share \|μ\| > 1.5 (tanh saturation) |
| `p_zoom`, corr(p_fire, p_zoom) | trigger/zoom coupling |

Noise floor: under ~300 counts (`n` aligned & close) the ratio is noise.

Run-note records by their date: `ratio` has this definition from 2026-11-10; durations in
seconds before 2026-11-11 are 3× too large; `landed`, `hit/sh`, `h<5°`, `shots<5°` before
2026-11-27 counted a group of k shells k times (`landed` 2–8 % too high, `h<5°` up to 0.02 too
low, `hit/sh` within 0.004).

## 4. Dedicated readings — run as they are

- Reserve (dump, opening salvo, does it empty its reserve, does it save shells): `.venv/bin/python
  .claude/skills/probe-checkpoint/scripts/reserve_reading.py <run>/probes/save_K_side<S>
  [reference exports…]` (≈ 5 s) — shells fired per tank by 1–30 s, first empty reserve, emptied
  by 3–30 s, dry among the living, mean ± sd over episodes, (first − reference) / se per
  reference. A tank killed before emptying counts as not emptied.
- Far aim (does it aim from far): `.venv/bin/python
  .claude/skills/probe-checkpoint/scripts/far_aim_reading.py <name>=<export prefix> …` (≈ 1 s) —
  per best-target distance bucket, armed share within 5°, shots, hit / shell, median angle at
  fire.
- Panorama (does it use the panorama): a second pass with `--swap_panorama`, same side /
  episodes; read turret < 5° per episode, as is vs swapped (570 s36: −0.15, read).

## 5. Interpret

- Place the checkpoint: index = K × `save_every`, curriculum D at that index, CSV around it
  (skill `analyze-run` if `<kdir>/analysis.md` is missing or stale).
- Compare to the markers of `<kdir>` at the same D and the same side, within the noise floor.
  `save_0` is the random reference.
- Side 550 = mid-range competence, side 1000 = cruise conditions. Read both.
- Aim learning shows as a **negative** correlation between action mean and signed error,
  measured per error bucket.
- Known traps: trigger flat vs angle at any level = no learning; raw selectivity distorted by
  the spawn reflex, hence step ≥ 10; "broken turret" in game = usually the empty reserve; CSV
  `Hd` ≈ zoom entropy, so the trigger is readable here only.
- A probe run to decide a hypothesis: apply the decision rule written beforehand (prediction if
  true / if false) and state the verdict.

## 6. Write `<kdir>/probes/save_K.md`

English. Header (run, save, index, D, binary + commit, compatibility, sides / episodes / mode),
summary table, reading (trigger, shooting, dump, aim, heads), comparison to markers at the same
D, conclusions established vs noise, next probes or saves worth running. Short chat summary. A
newly established fact updates `<kdir>/run.md`.

Rationale: φstrong-inference, φexperiment-memory
