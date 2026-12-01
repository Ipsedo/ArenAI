# Game-rule training (no refill) and spaced spawn

## Status

`validated` — 2026-12-01, tree at `1e4321f8`. Execution: a later session (developer: « Terminer ici »).

Decided by the developer (verbatim): « créer moi un plan pour les deux », after the two
directions were put to them as « entraîner sous la règle du jeu (pas de recharge, tank à sec
vivant et ciblable) avec un spawn qui impose la distance entre tanks ». This validates the two
principles only. Every piece below is validated by its own gate answer, recorded in
**Validated pieces**.

Pieces answered on 2026-12-01: see **Validated pieces**. Not decided: every line of **Open
pieces**.

Two Features, two commits: **F1** (game rule) and **F2** (spaced spawn); **one** tactical
training carrying both, imposed by the developer (G5, verbatim in **Validated pieces**): the
effect of F1 and the effect of F2 will not be separable in that run, and the run is not
comparable with the runs before it.

## Why

Source: `.claude/knowledge/runs/2026-12-01-13-29-33_ElMatador_train_563_ppo_liquid/probes/save_15_environment_audit.md`
(run 563 save 15, train-rule probe, sides 550 / 1000, plus game matches sides 500 / 1000; raw
CSVs under `outputs/train_563_ppo_liquid/{probes,matches}/`). Train-rule indicators, no game
verdict (M7).

- Engagement radius ≈ 100 m: median |yaw| to the nearest enemy 86-94° beyond 100 m (chance 90°);
  hit/shell 0.60 / 0.38 / 0.07 / ≤ 0.04 at < 50 / 50-100 / 100-200 / > 200 m; 60-66 % of shots
  with no enemy within 5° of the gun axis.
- The refill prices a shell at ≤ 0.04 raw (10 shells for 0.25 + lost potential ≈ 0.17) against
  0.3-0.6 raw per hit ⟹ break-even hit probability 3-9 % in training; the game (no refill, +2
  shells per hit) needs > 50 % to stay armed. Critic price of a shell far from any enemy: 0.015
  raw; fire rate there does not fall as the reserve empties.
- The refill teleport delivers the targets: lives of 7-10 s (median), 4 teleports per
  tank-minute, 53-58 % of hits within 10 s after the shooter's own teleport, closing rate toward
  the nearest enemy at 100-300 m +0.1 to +0.25 m/s (no approach), 65-78 % of lives without a hit.
- The curriculum side does not set the engagement distance: nearest enemy median 107 m at side
  550, 147 m at side 1000; uniform spawn gives a mean nearest neighbour of $0.5\,D/\sqrt{N}$
  (49 / 88 m) with no lower bound.

Refuted or set aside (same note): aim rate gain as the binding limit under 200 m; chase-camera
pull-in (≈ 1.7 % of decisions, slope proxy); dump as a rational exit from incoming fire; a
death after N s without a hit (removes 44-73 % of tanks whatever N in 10-30 s, hides a timer the
observation does not carry, makes holding fire costly); death at empty reserve (a hand-set
constant for $V(s,0)$, removes an easy target for the armed tanks).

Known limits of the direction, measured on the same checkpoint:

- First-life reading: 95-98 % of tanks dry or dead by 30 s ⟹ under F1 the first episodes last
  ≈ 30 s instead of 180 s; reset cost per episode not measured.
- Game matches: after 30 s the armed tanks land 0.44-0.96 hit per armed tank-minute, nearest
  enemy at a median 190-242 m ⟹ F1 removes the free shell, it does not create approach or far
  aim; F2 is what brings armed tanks and targets within a controlled distance.

Prior decisions touched (`docs/decisions.md`): « empty reserve as death (10-25), penalised
terminal state (10-30), no respawn (11-13, reverted) » — removed, current rule refill + 0.25;
« value bootstrap on the last state at the episode time limit » — validated, kept. The developer
re-opens the no-refill rule himself with this plan; the new evidence is the list above.

## Design

```mermaid
flowchart TD
    step["TrainTankEnvironment::step (one decision, action_repeat frames)"]
    empty{"tank i: reserve empty,\nno shell in flight?"}
    old["TODAY: reward -0.25, truncated, respawn_tank(i)"]:::removed
    stay["F1: nothing. Tank stays alive, fire masked by can_fire"]:::added
    alldry{"no living tank armed\nand no shell in flight?"}:::added
    end0["F1: episode ends, truncated on every living tank (value cut to 0)"]:::added
    limit{"nb_steps > max_episode_steps?"}
    boot["episode ends, bootstrap V(s_T) (unchanged)"]
    go["next decision"]
    step --> empty
    empty -- yes --> old
    empty -- yes --> stay
    empty -- no --> alldry
    stay --> alldry
    alldry -- yes --> end0
    alldry -- no --> limit
    limit -- yes --> boot
    limit -- no --> go
    classDef removed stroke-dasharray: 5 5,color:#993C1D
    classDef added stroke-width:2px,color:#0F6E56
```

Legend: dashed coral = removed by F1; bold teal = added by F1; plain = unchanged.

```mermaid
flowchart LR
    train["train.cpp / probes / match / GameSession"] -->|"reset(width, height, economy)"| base["BaseTanksEnvironment::reset_physics"]
    base --> law["F2: spaced placement (arenai_core, internal)"]:::added
    base -. "respawn_tank(index)" .-> tank["EnemyTank::respawn → JoltTank::teleport,\nrestore_life_items → LifeItem::restore"]:::removed
    classDef removed stroke-dasharray: 5 5,color:#993C1D
    classDef added stroke-width:2px,color:#0F6E56
```

Legend: dashed coral = refill chain, removed in the F1 commit; bold teal = new placement law,
internal to `arenai_core`; arrows = calls, dependency order unchanged
(`model → core → agent → desktop`).

### F1 — game rule in `TrainTankEnvironment`

Symbols: $s$ state, $n$ shells left, $V(s,n)$ value, $c(s,n) = V(s,n) - V(s,n-1)$ price of a
shell, $\gamma$ discount, $r_t$ reward.

- Today: at empty reserve, $r_t \mathrel{-}= 0.25$, `truncated` ⟹ GAE cut, $V(s,0) = -0.25$,
  hence $c \le 0.04$.
- F1: no penalty, no cut, no teleport. $V(s,0) = -\mathbb{E}[\text{received} + \text{death} \mid
  \text{dry}]$, set by the match itself; a dry tank stays a target (hit reward and +2 shells for
  the shooter).
- Episode end, added: $\forall i$ alive: `is_out_of_shells()` ∧ ¬`has_shells_in_flight()`.
  From that state no hit and no damage can happen any more; the remaining return of every tank
  is 0 except for a flip or an arena exit. On that last step every living tank is returned
  `truncated` ⟹ `episode_cuts` zeroes its next value and the shaping drops $\gamma P(s')$.
- Unchanged: death (done), time limit (bootstrap on the closing state), reward terms, aim
  potential shaping $r' = r + \gamma P(s')(1-e) - P(s)$ with $e$ = done ∨ truncated.
- No new shared surface: the end condition reads `EnemyTank::is_out_of_shells()` and
  `has_shells_in_flight()` through `apply_on_enemies`, as the refill test does today
  (`train_environment.cpp:125-134`).
- Consequence, not a piece: `arenai_agent_probe`, `arenai_agent_sigma_gradients`,
  `trigger_gradients`, `drive_cut_replay` run `TrainTankEnvironment` ⟹ the train rules lose the
  refill there too; a `truncated` row in their exports then means « episode ended all dry ».
  No option to keep the refill (doctrine: no disable option); old runs are probed with a binary
  built at their commit.

Metrics (F1-c): `ep` = duration of the episode in seconds, one sample per reset; `dry` = share
of the decisions of living tanks taken with an empty reserve, one sample per decision step; both
in the CSV and in the progress bar (`get_metrics`). `s` leaves the progress bar and stays in the
CSV (`get_csv_only_metrics`).

Refill chain left without a product caller by F1 (`grep` 2026-12-01, tests excluded), removed in
the F1 commit:

```cpp
// arenai_core/include/arenai_core/environment.h (protected) — caller: train_environment.cpp:131
void respawn_tank(int index);
// arenai_model/include/arenai_model/tank.h — caller: environment.cpp:198
virtual void respawn(glm::vec3 chassis_pos) = 0;
// arenai_model/src/tank/jolt_tank.h — callers: jolt_enemy_tank.cpp:312-313
void restore_life_items() const;
void teleport(glm::vec3 chassis_pos) const;
// arenai_model/include/arenai_model/item.h — caller: jolt_tank.cpp:202
void restore();
```

plus the private `spawn_width`, `spawn_height` of `BaseTanksEnvironment` (read only by
`respawn_tank`). Test users: `arenai_core/tests` (`tests_environment.cpp:360, 429`, helper
header lines 16, 26), `arenai_model/tests` (`tests_enemy_tank.cpp:205, 385, 443`,
`tests_proprioception.cpp:257`, `tests_aim.cpp:230`).

### F2 — spaced spawn

Symbols: $w, h$ spawn rectangle (m), $N$ tanks, $x_i$ spawn position of tank $i$, $\kappa$
spacing fraction, $\eta$ packing fraction.

$$\|x_i - x_j\| \ge d_{min} = \kappa\sqrt{\frac{w\,h}{N}} \quad \forall i \ne j, \qquad
\eta = \frac{N\pi (d_{min}/2)^2}{w\,h} = \frac{\pi\kappa^2}{4}$$

- The law is scale-free: a spawn of side $D$ is the zoom by $D$ of one fixed hard-core law, so
  the existing curriculum on the side becomes a curriculum on $d_{min}$ with no change to
  `ProgressCurriculum`, to the CLI or to the `side` / `D` metrics. Their unit is unchanged; the
  nearest-neighbour distance at equal `D` is not comparable with runs before F2.
- $N = 32$: $d_{min} = 0.106\,D$ at $\kappa = 0.6$ ⟹ 27 / 58 / 106 / 212 m at $D$ = 250 / 550 /
  1000 / 2000. Uniform today: mean 22 / 49 / 88 / 177 m, minimum ≈ 0. $N = 16$ (game):
  $0.15\,D$.
- Sampling: sequential dart throwing in the rectangle, a candidate is rejected when closer than
  $d_{min}$ to an accepted one; jamming limit of that process $\eta \approx 0.547$
  ($\kappa \approx 0.83$); at $\kappa \le 0.7$ ($\eta \le 0.385$) rejections stay rare. A layout
  that fails 100·N consecutive candidates is redrawn from scratch.
- Arena: `ArenaTerrain::half_extent` 2000 ⟹ sides up to ≈ 3600 m fit; the default final side
  (1000) is not changed by this plan, a larger one goes on the command line of the tactical
  training.
- Code (F2-a): internal to `arenai_core`, one caller (`BaseTanksEnvironment::reset_physics`),
  `reset(float, float, const model::ShellEconomy &)` unchanged, no call site rewritten outside
  the module. Every caller gets the law: training, probes, match and the desktop game (16 tanks,
  side 500 ⟹ enemies at least 75 m apart).

```cpp
// arenai_core/src/spawn_placement.h (new, internal to the module)
// tank positions (x, z) at least SPACING_FRACTION * sqrt(w * h / count) apart
std::vector<glm::vec2> spaced_positions(
    int count, float width, float height, std::mt19937 &rng);
```

  `SPACING_FRACTION` = $\kappa$ = 0.6, a constant of that file.

## Validated pieces

All answered by the developer on 2026-12-01 through `AskUserQuestion`.

- **F1-a** (G3) — empty reserve: « Règle du jeu pure » — no penalty, no cut, no refill, no
  teleport; the tank stays alive and targetable, its fire masked.
- **F1-b** (G3) — « all dry » end: « Fin, valeur coupée à 0 » — the episode ends, `truncated` on
  every living tank.
- **F1-c** (G2) — metrics: « ajoute les au csv et à la progress bar et enlève la métrique s de
  la progress bar » — `ep` and `dry` in CSV and progress bar; `s` CSV-only.
- **F1-d** (G1) — refill chain: « Dans le commit F1 » — the five declarations listed in
  **Design**, the private `spawn_width` / `spawn_height`, and their tests rewritten on fresh
  tanks.
- **F2-a** (G1 + G2) — « Loi interne, partout » — signature of **Design**, `reset` unchanged,
  the desktop game included.
- **F2-b** (G3) — « κ = 0,6 ».
- **Order / G5 imposition** — typed by the developer: « il n'y a plus le temps et
  excpetionnellement on va faire les deux en même temps. Ce run ne sera pas comparable mais
  c'est ok ». Lost attribution, to copy into the `analysis.md` of that run: any difference with
  563 or earlier runs is F1 + F2 together (plus the `gae_lambda` 0.95 of `1e4321f8`), never one
  of them.

## Open pieces

- **Tactical training** (G4) — one run with F1 + F2, launched by the developer. The question
  (hypothesis, stopping point, saves read, cost, command line with the final spawn side) cannot
  be asked yet: its cost in wall-clock per index waits for the smoke run of step 5.
- **Curriculum thresholds** (G2) — `curriculum_ratio_low` 0.3 / `curriculum_ratio_high` 0.5 are
  kills per tank per probe episode, measured so far with refills. Waits for evaluator E3: asked
  only if the measured kills per tank under the new rules cannot reach 0.3 at the lowest side.
- **Player in the spaced spawn** — the player tank spawns at a fixed (0, −40, 40)
  (`game_environment.cpp:223`, `match.cpp:266`) after the enemies are placed; whether the law
  keeps the enemies away from it is not in this plan (Out of scope) unless the developer asks.

## Steps

F1 (one commit, `feat(agent)`):

1. `arenai_agent/src/core/train_environment.{h,cpp}`: delete the refill block
   (`train_environment.cpp:125-134`), `EMPTY_RESERVE_PENALTY`, `empty_reserve_penalty`; add the
   « all dry » term to `is_episode_terminated()` and, per F1-b, the `truncated` flags of that
   last step. Verification: new tests in `arenai_agent/tests/src/tests_core/` — a tank emptied
   stays alive, is not truncated, keeps its position; the episode ends on the step where the
   last armed living tank is dry with no shell in flight, with `truncated` on the living tanks.
2. Metrics: `ep` and `dry` added to `get_metrics`; `s` moved to `get_csv_only_metrics`.
3. Remove the refill chain (five declarations, their definitions, `spawn_width` /
   `spawn_height`); rewrite the listed tests on fresh tanks.
4. Probes: `grep -n "truncated" arenai_agent/probe/*.cpp` — exports keep their columns; fix any
   comment made false. Harness wording that states the refill as a train rule: `CLAUDE.md` (M7
   line), `docs/rl_method.md` (« Train rules / game rules », first-life reading),
   `.claude/skills/{analyze-run,compare-runs,probe-checkpoint,probe-timeline,game-match}/SKILL.md`,
   `.claude/skills/probe-checkpoint/scripts/probe_metrics.py` and its tests,
   `.claude/skills/rl-hypothesis/scripts/{reward_landscape,aim_hold_credit}.py` — each read,
   then updated for runs after F1 without breaking the reading of older runs.
5. `docs/ARCHITECTURE.md` (lines 348, 410, 748: `respawn`, `respawn_tank`, « penalised and
   respawned »), `docs/USAGE.md` if a described behaviour changes; skill `final-check`; smoke run
   in the scratchpad (a few minutes): no NaN, saves load, probe reads them, and the two numbers
   E2 needs.

F2 (one commit, `feat(core)`):

6. `arenai_core/src/spawn_placement.{h,cpp}` with `spaced_positions` and `SPACING_FRACTION`
   0.6; `reset_physics` uses it for the tanks (the props keep their uniform spawn). Verification: unit test — for several $(w, h, N)$ every pair
   is at least $d_{min}$ apart, all positions inside the rectangle, a fixed seed gives a fixed
   layout.
7. Golden images of `arenai_core` and any test asserting spawn positions: re-run
   `./scripts/goldens_docker.sh`; a change is intended only if the scene of the golden places
   tanks through `reset` (then `--regenerate`, stated in the commit).
8. `docs/ARCHITECTURE.md` (line 522 « random positions in the spawn rectangle »),
   `docs/USAGE.md` (lines 37, 117-119, and every `--spawn_side` row: the side now sets
   $d_{min}$); skill `final-check`.

Close (each Feature): row in `docs/decisions.md`; facts about runs to the knowledge base; the
commit that lands the last step of the last Feature deletes this file, earlier commits remove
their done steps and set **Status** `in progress`.

## Evaluators

Written before the code (M1). Launches go through G7.

- **E1 — unit tests** of steps 1 and 6. Decision: all green, else the step is not done.
- **E2 — smoke sizing (F1)**. Metric: mean episode duration (s) and decisions per wall-clock
  hour, smoke run of F1 against the same binary before F1, same options, untrained agent.
  Prediction if the reset cost is negligible: decisions/hour within 20 % of before; if not: a
  drop beyond 20 % ⟹ report it to the developer before F1-train (the reset path becomes a piece
  of its own). Noise: one run each, a few minutes. Cost: two smoke runs.
- **E3 — armed-on-dry reading (F1 + F2 tree)**. Instrument: `arenai_agent_probe` built on the
  new tree, checkpoint 563 save 15 (same network, loads unchanged), sides 250 / 550 / 1000, the
  options of the existing 563 probes. Metric: hits per armed living tank-minute after 30 s, and
  kills per tank per episode. Reference: 0.44-0.96 hit per armed tank-minute in game matches
  (nearest enemy 190-242 m). Prediction if staying armed pays once targets are near (side 250,
  $d_{min}$ ≈ 27 m with F2): well above 1; if false: 0.4-1 at every side ⟹ the shell keeps no
  value for a policy of this level and F1-train starts from a known flat trigger landscape —
  said to the developer in the G4 question. Kills per tank at side 250 under 0.3 ⟹ ask
  **Curriculum thresholds**. Noise: 4 episodes per side as in the existing probes; duration
  taken from the previous probe logs at launch.
- **Tactical training (G4)**, one run with F1 + F2, read on game outcomes only (M7):
  `arenai_agent_match`, 8 matches, seeds 0-7, sides 1000 and 500, at the saves fixed in the G4
  question: living tanks dry at 10 s / 30 s, `all_dry` ends, hit/shell, kills per tank, player
  hit. Run 563 at the same saves is shown beside it as context only: by the developer's
  imposition the run is not comparable, so no « confirmed / refuted » is drawn for F1 or F2
  separately; the only verdict is the developer's game label on that run.

## Out of scope

- Whether far aim becomes learnable: this plan removes the lack of need (free shells, delivered
  targets, uncontrolled distance), not a credit or perception limit.
- Reset cost optimisation, if E2 shows it matters.
- The other structural points of the audit: unnormalised state vector, per-item random colours,
  hit reward landing at impact, actor hidden state across teleports (moot after F1).
- Defaults of `--final_spawn_*`, `--nb_tanks`, `--max_episode_steps`, `gae_lambda` (0.95 at
  `1e4321f8`).
- Player tank position in the spaced spawn of the game.
