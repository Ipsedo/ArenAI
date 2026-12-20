# Plan — one-frame lag of the model matrix under the fixed step

## Status

`draft`, 2026-12-08.

- Decided by the developer (2026-12-08): the principle. Question put: « supprimer le retard d'une
  image physique entre ce que l'agent voit (et ce que la récompense de visée mesure) et la pose
  réelle d'où part l'obus, en simulation à pas fixe (entraînement, sondes, matchs) ? » — answer:
  « Oui, rédige le plan ».
- The premise of that question was partly wrong (see **Why**, « scope »): the main vision's
  camera is not late. The scope was re-put on the true facts and decided (2026-12-08):
  « Instruments seuls ».
- Superseded the same day by the developer's order (2026-12-08, verbatim): « alors dans cet
  ordre : tu le corriges (proprioception/panorama/corps déssinés) pour les matchs et sondes et
  tu re-testes les hypothèses qui ont été réfuté avant. Puis si c'est concluant on le code sur
  l'entrainement ». Read as two stages:
  1. **Diagnostic stage, no product code**: probes and matches run on a throw-away build whose
     model matrices are on the true pose (`get_interpolation_delta()` returning 0: proprioception,
     panorama camera, drawn bodies, exported geometry, oracle, `aim_p`), checkpoint 570 save_36;
     the hypotheses refuted during the investigation are re-tested on it. A probes-and-matches-only
     switch in the product would be a mode flag (I4): the throw-away build is the vehicle.
  2. **Product stage, only if stage 1 is conclusive**: the root fix (every reader, training
     included) — P1 becomes « root », P2 is re-put on D1 / D2 / D3, former P3 (desktop) and P4
     (tactical training) come back. Nothing of it is validated yet.
- « Conclusive », written before the re-tests: a hypothesis refuted earlier changes verdict on
  the corrected readings, or the game match of 570 save_36 on the corrected build moves a game
  outcome beyond the match-to-match sd against its reference match. Known beforehand: at
  inference the checkpoint, trained under the lag, keeps its hit/shell (0.53 vs 0.51 at
  60–100 m) with perturbed inputs — every re-test on it mixes true readings and shifted inputs;
  control = a second throw-away build with the inputs late as trained and only the exported
  geometry on the true pose.
- Stage 1 done (2026-12-08, note §15): two verdicts overturned on the corrected readings (the
  command follows the fine error — gain 1.8, R² 0.5 — and the error at the shot predicts the
  hit); the game match on the corrected build moves no outcome beyond the sds (hit/shell 0.34 vs
  0.33 at side 500, 0.13 vs 0.14 at side 1000). Conclusive for the readings, not for the game.
- Not decided: whether stage 2 follows, and everything of it.

## Why

Investigation « run 570 ne vise et ne tire pas de loin » (PPO liquid, save_36 ≈ 985 k, side 500,
train rules), note
`.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/probes/save_36_far_cause.md`
§12–14 and its last section.

Code facts (tree at `2a399c9b`):

- `JoltItem::get_model_matrix()` (`arenai_model/src/jolt_item.cpp`) extrapolates each active
  dynamic body by `dt = engine.get_interpolation_delta()` along its linear and angular velocity.
- `JoltPhysicEngine::get_interpolation_delta()` returns `local_time - wanted_frequency`
  (`arenai_model/src/jolt_engine.cpp`). `step(delta)` adds `delta` to `local_time` and removes
  whole fixed steps once it reaches `wanted_frequency`.
- Training, probes and matches call `step(wanted_frequency)`: `local_time` is 0 after every step,
  so $dt = -\tfrac{1}{30}$ s: **every model matrix is the body one physics frame in the past**.
  The desktop game passes the real frame time: there $dt \in [-\tfrac{1}{30}, 0)$ is a render
  interpolation.
- Readers of `get_model_matrix()` — late under the fixed step: drawn bodies (vision and
  panorama), `PanoramaCamera::pos` / `look`, part positions and axes of
  `JoltEnemyTank::get_proprioception` (velocities are true), `TrainTankEnvironment::aim_geometry`
  (every probe export of `yaw`, `pitch`, `best_*`; the oracle's servo and trigger),
  `TrainTankEnvironment::aim_potentials` (shaping reward), the geometry of
  `arenai_agent/probe/match.cpp`, `BaseTanksEnvironment` arena test, `JoltEnemyTank` hit
  direction and nearest-enemy reads.
- Readers of the true body (`GetWorldTransform()`): the shell spawn
  (`CanonItem::produce_jolt_items`, run by `JoltPhysicEngine::step` before
  `physics_system->Update`), and the **main vision's camera** (`view::CollisionCamera(canon_item)`,
  `CanonItem::pos` / `look` / `up`).

Scope: the optical axis of the 256 × 128 view is the true gun axis; a target at the centre of
the image is truly aligned. What is late for the agent is its proprioception (part axes), its
panorama camera, the bodies drawn (its own barrel in its own image) and the shaping reward. What
is late for Claude is every exported aim error and the oracle.

Measurements (throw-away build with `get_interpolation_delta()` returning 0, same checkpoint;
probes `outputs/train_570_ppo_liquid/probes/save_36_side500_nolag_*`, script
`.claude/skills/rl-hypothesis/scripts/hit_like_for_like.py`):

| hit/shell, both errors < 1° at the fire decision, clear path | 60–100 m | 100–150 m |
|---|---|---|
| oracle gun and trigger (late geometry, still gun) | 0.906 | 0.826 |
| policy yaw, oracle pitch and trigger, late geometry | 0.791 | 0.584 |
| policy yaw, oracle pitch and trigger, zero delta | 0.944 | 0.901 |
| policy pitch, oracle yaw and trigger, late geometry | 0.803 | 0.539 |
| policy pitch, oracle yaw and trigger, zero delta | 0.921 | 0.812 |

- The oracle's trigger on a late axis loses 0.15 / 0.32 of hit with a gun in motion: an
  instrument effect.
- The plain policy with the zero delta: hit/shell over all shots 0.701 / 0.527 / 0.269 at 0–60 /
  60–100 / 100–150 m against 0.700 / 0.507 / 0.275 — unchanged; its inputs are perturbed
  (decisions with the nearest enemy within 5°: 0.204 against 0.283 at 60–100 m).
- Exported aim errors carry ≈ 1° of noise for this policy's gun (true motion 2.8–3.2° per
  decision): the supervised readers of the fine error floor near 0.9° whatever the architecture
  (§11), the servo fit of §7 and the head reading of §8 are lower bounds.
- Refuted on the way: « the shell leaves after the fire decision's command is applied » (it
  leaves before the frame is integrated); « the agent's main view is one frame late » (camera on
  the true pose); « each gun axis driven by the policy costs hits at equal aim error » (the
  errors were late).
- No evidence that the lag costs the policy hits. The case for the change is: instruments that
  measure the pose the shell leaves from, and a simulation state read at one time by every
  reader. Its effect on learning is unknown.

## Design

Under the fixed step every reader of the simulation state must see the pose of the frame just
simulated, $\theta(k)$, as the shell and the main camera do; today
$\theta_{read}(k) = \theta(k) - \omega(k) \cdot \tfrac{1}{30}$ with $\theta$ the true angle of a
body about its rotation axis, $\omega$ its angular velocity, $k$ the physics frame.

```mermaid
flowchart LR
    body["Jolt body, true pose θ(k)"]
    mm["get_model_matrix(): θ(k) + ω·dt, dt = local_time − 1/30 s"]
    shell["shell spawn"]
    cam["main vision camera"]
    draw["drawn bodies (vision, panorama)"]
    pano["panorama camera"]
    prop["proprioception axes and positions"]
    geom["aim_geometry: exports, oracle"]
    pot["aim_potentials: shaping reward"]
    match["match geometry"]
    body --> shell
    body --> cam
    body --> mm
    mm --> draw
    mm --> pano
    mm --> prop
    mm --> geom
    mm --> pot
    mm --> match
    classDef truth fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef late fill:#FAECE7,stroke:#993C1D,color:#712B13
    class body,shell,cam truth
    class mm,draw,pano,prop,geom,pot,match late
```

Legend: green = on the true pose today; coral = one physics frame late under the fixed step
(dt = −1/30 s), interpolated in the desktop game (dt ∈ [−1/30 s, 0)).

Candidate places for the fix (piece P2, signatures to be fixed through `design-gate` once P1 is
answered — none is validated):

- **D1 — extrapolate forward**: `get_interpolation_delta()` returns `local_time` (time since the
  last physics update). Fixed step ⟹ 0, every reader exact, no signature changes. Desktop: the
  render shows the present instead of one frame back (extrapolation instead of interpolation;
  possible overshoot at contacts) — a visible behaviour change of the game.
- **D2 — the engine is told**: the render latency is injected at construction
  (`model::make_physic_engine`, `core::BaseTanksEnvironment` constructor); fixed-step
  environments build an engine without it, the desktop keeps it. Shared surfaces:
  `make_physic_engine`, `BaseTanksEnvironment`.
- **D3 — state and render transform separated**: `model::Item` gains a true-pose read next to
  `get_model_matrix()`; simulation readers (proprioception, panorama camera, aim geometry, aim
  potential, match) move to it, drawing keeps the interpolated matrix. Shared surface:
  `model::Item`.

## Validated pieces

- Principle: remove the lag under the fixed step (2026-12-08, « Oui, rédige le plan »). Validates
  the principle only.
- **P1 — scope** (2026-12-08, « Instruments seuls »; options put: everything at the root /
  instruments only / nothing in the product for now): only the instruments move to the true
  pose — `TrainTankEnvironment::aim_geometry` (probe exports, oracle servo and trigger) and the
  geometry of `arenai_agent/probe/match.cpp`. The agent's inputs (proprioception, panorama
  camera, drawn bodies) and its shaping reward (`aim_potentials`) are **not** touched: existing
  checkpoints must behave identically. Consequences: no formulation change (no G3), no tactical
  training (former P4 dropped), the desktop game untouched (former P3 dropped), D1 and D2 of
  **Design** excluded (they move every reader).

## Open pieces

- **P2 — where the instruments read the true pose** (G1, skill `design-gate`). The readers need
  the full true frame of the canon and of the chassis (axes and origin: `aim_geometry` inverts
  the canon matrix and uses the chassis axes), for every tank. `model::Item` exposes only
  `get_model_matrix()` (late). Options to put, with exact signatures, once `design-gate` has run.

## Steps

Ordered.

1. `design-gate` on P2, answer recorded here; commit of the plan change.
2. Failing test first (`arenai_model/tests` or `arenai_agent/tests`, by P2): a tank whose turret
   rotates at a known rate, one fixed step; the gun axis the instrument reads against the axis a
   shell leaves along (`CanonItem::get_fire_pose`) — off by $\omega/30$ today.
3. The true-pose read at the place chosen in P2.
4. `TrainTankEnvironment::aim_geometry` and the geometry of `arenai_agent/probe/match.cpp` moved
   to it. `aim_potentials`, `JoltEnemyTank::get_proprioception`, `PanoramaCamera` and the drawing
   untouched.
5. Docs in the same commit: `docs/ARCHITECTURE.md` (the sentence « `step()` therefore returns
   images of the frame it just simulated »: state that bodies are drawn, and the proprioception
   and aim potential read, one physics frame late under the fixed step, the camera and the shell
   on the true pose), `docs/USAGE.md` if a probe or match column changes meaning,
   `docs/decisions.md` (one row: instruments on the true pose, root fix set aside), knowledge
   base (`INDEX.md`: probe and match exports before this commit log the gun one frame late).
6. Skill `final-check`.
7. Evaluators below.

## Evaluators

Written before the code (M1). Launches go through G7.

- **E1 — unit**: the test of step 2 passes; angle between the read axis and the true axis
  < 1e-4 rad after a fixed step at any turret rate.
- **E2 — oracle trigger on a moving gun**, 570 save_36, side 500, 4 episodes,
  `--oracle --oracle_tolerance 1 --oracle_policy_yaw`, script `hit_like_for_like.py`: hit/shell
  at both errors < 1° and clear path ≥ 0.90 at 60–100 m and ≥ 0.85 at 100–150 m (throw-away
  build: 0.944 / 0.901; today 0.791 / 0.584). Below ⟹ the product fix does not do what the
  throw-away build did: stop.
- **E3 — label noise gone**: frames and features exported with the new binary (16 episodes,
  every frame), `fine_error_supervised.py --arms same,crop --epochs 15 --folds 2`: yaw RMSE at
  60–150 m under 0.6° if the 0.9° floor was the late label (today 0.88° / 0.95°); still ≥ 0.85°
  ⟹ the floor has another origin, recorded as such.
- **E4 — inputs untouched**: 570 save_36, deterministic probe, 1 episode, same seed, binary
  before / after: every non-geometry column of the decisions CSV identical (`mu_*`, `sigma_*`,
  `p_fire`, `p_zoom`, `value`, `aim_p`, positions); any difference ⟹ an input or the reward
  moved, the change is wrong. If the probe has no seed option the check is made on the first
  decision of the episode only (same reset) and recorded as such.

## Out of scope

- Why the policy fires at a true aim error of 2–3° (the open cause of the far-aim deficit): not
  addressed by this plan; the true labels it delivers are what its measurement needs (§7, §8 and
  the error at fire of the note redone after E3).
- The lag of the agent's inputs and of the shaping reward (root fix): set aside by P1.
- The 2-decision response of the turret and canon hinges, the fire/aim head coupling, the aim
  potential's weight: untouched.
- The desktop game's render smoothing beyond what P3 decides.
