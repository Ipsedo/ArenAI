---
name: game-match
description: A run or checkpoint must be judged, ranked or declared improved, or the developer is about to be told which save to play — matches under the desktop game's rules with arenai_agent_match (no refill of a dry tank, deterministic agent, 16 tanks, idle player tank, game shell economy). « est-ce que ce run est bon », « bon en jeu », « lequel est le meilleur », « ça donne quoi en jeu », « évalue le run ».
---

# Game match — the verdict instrument

## Doctrine

- Only the game judges: "good / better in game" rests on game outcomes, and this instrument
  produces them (`.claude/skills/rl-hypothesis/method.md`).
- A match result is a prediction of the developer's verdict; the verdict is theirs
  (`.claude/knowledge/game_labels.md`).
- Bad news first.
- The game labels judge the instrument: a reading that ranks labelled checkpoints otherwise than
  the developer did is a wrong instrument.

## The instrument

`arenai_agent/probe/match.cpp`: `MatchEnvironment` replays
`DesktopGameEnvironment::play_frame` + `GameSession::play_frame` headless — agent built by the
public `AgentFactory` (deterministic, the game's loading path, fresh per match),
`GAME_SHELL_ECONOMY`, no respawn, idle player tank at the game spawn, decide/observe cadence of
the game. A match ends at `--max_seconds` (300), when no enemy is alive, or when no living enemy
has a shell left (`all_dry`). Gaps with a real game: the player does not move or shoot; no
line-of-sight test in « trouve »; the match goes on after the player's death.

`<kdir>` = the run's folder in the archive `.claude/knowledge/`, printed by `.venv/bin/python
.claude/skills/analyze-run/scripts/run_identity.py <run>`. Read that folder and
`game_labels.md` only; anything measured on another run ⟹ sub-agent `archivist`.

## 1. Binary ↔ checkpoint

The network and the environment are the binary's. `build/arenai_agent/arenai_agent_match` serves
a run whose effective commit equals the binary's on inference and model code (check of
`probe-checkpoint` §1). Any other run: build `match.cpp` at the run's commit — git worktree in
the scratchpad, copy `arenai_agent/probe/match.cpp` and its CMake stanza, `make
arenai_agent_match`, copy the executable and every `lib*.so` to `<run>/match_bin/`, remove the
worktree; run with `LD_LIBRARY_PATH=<run>/match_bin`. `match.cpp` uses public API only: it
compiles unchanged back to `db9a825a` (552).

## 2. Play

```shell
<bin>/arenai_agent_match <agent> --run_folder <run> --save save_K --resources_folder resources \
    --output <run>/matches/save_K_side<S> --nb_matches 8 --spawn_side <S> --cuda
```

- Sides **1000 and 500**, 8 matches each, seeds 0–7 (default): two checkpoints face the same
  spawns.
- "Last save" ⟹ `save_K` = `python3 -c "import sys; sys.path.insert(0,
  '.claude/skills/probe-checkpoint/scripts'); import probe_checkpoint as p;
  print(p.last_save('<run>'))"` at launch time, the same K as the probe of that request (`ls`
  sorts `save_10` before `save_9`).
- With a training on the same GPU: ~65 s per match, **~9 min per side of 8 matches, ~18 min per
  checkpoint** — the figure of the launch gate (`CLAUDE.md` § Gates) and of the launch line
  (`.claude/rules/answers.md`). A match the developer asked for themself is already authorised.

## 3. Read

```shell
python3 .claude/skills/game-match/scripts/match_metrics.py <name>=<prefix> [<ref>=<prefix> …] [--json out.json]
```

Mean ± sd over matches, per criterion, in the developer's order:

| criterion | metrics |
|---|---|
| trouve les ennemis | armed time with the canon axis < 5° of a living target; time to first target < 5° |
| reste dangereux longtemps | share of living tanks with an empty reserve at 10 / 30 / 60 / 120 s; living time spent dry; armed tanks at the end; matches ending `all_dry` |
| touche le joueur | impacts on the idle player, first impact, player killed, time of death, shooter-to-impact distance (median, share > 100 m) |
| touche et tue les autres | hits / tank, kills / tank, shells / tank, hit / shell, tanks without a hit |
| tenue visible | canon elevation armed and dry, armed share with canon < −5° |
| balayage | per tank-match share of turret commands in the majority direction (1 = one-way sweep), median \|turret command\| (sweep speed) |

## 4. Verdict

- Against a reference checkpoint played with the same sides, seeds and match count: the best
  checkpoint by game match so far (`archivist` names it).
- A gap counts only beyond the match-to-match sd of both columns; one seed per training run ⟹
  write « une graine » next to any attribution to a code change.
- Open with what is worse than the reference. More living tanks dry at 10 s or 30 s than the
  reference = worse on « reste dangereux », whatever the hits.
- Check every game label against the reading's ranking; on a mismatch, stop and report it.
- Trajectory: a run is judged on ≥ 3 saves, not on its last one.
- Before the developer plays a save: give them its game-match table and the prediction; after
  they play, append their words verbatim to `.claude/knowledge/game_labels.md` the same day.

## 5. Write `<kdir>/matches/save_K.md`

Match exports stay in `<run>/matches/`. English. Header (run, save, index, D, binary + commit,
sides, matches), table against the reference (bold best cell per row), what is worse first,
prediction of the game verdict, labels check. Short chat summary. Update `<kdir>/run.md` and the
run's line in `.claude/knowledge/INDEX.md`.

Rationale: φstrong-inference, φexperiment-memory, φtransmission-belt
