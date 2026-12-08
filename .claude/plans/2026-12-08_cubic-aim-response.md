# Plan — cubic aim response (non-linear gun command)

## Status

`validated`, 2026-12-08.

- Decided by the developer (2026-12-08): the idea. « donc en gros la commande cubique est une
  hypothèse validée ? je comprends l'idée et j'y adhère parfaitement. […] Si oui on rédige le
  plan direct », then, after being told that the mechanism is validated but not the cure and that
  only a training decides: « Oui, rédige le plan ». Validates the principle only.
- Pieces P1, P2, P3, P5 answered the same day through their gates (see **Validated pieces**).
- Not decided: nothing is left open.

## Why

Investigation « run 570 ne vise et ne tire pas de loin » (PPO liquid; saves 36 / 56 / 72 at
≈ 985 k / 1513 k / 1944 k; probes side 500, train rules), note
`.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/probes/save_36_far_cause.md`
§15–21. Every figure below is on true-geometry readings (throw-away builds; the product's probe
exports log the gun one physics frame late, see the plan `2026-12-08_model-matrix-fixed-step-lag.md`).

- Symptom, on true errors: near a target the gun never settles. Mean command gain 1.8 in yaw,
  1.2 in elevation (stable oracle: 0.3), error sign flips on 0.6 of decisions, gun yaw motion
  2.5° → 4.0° → 4.2° per decision at saves 36 / 56 / 72, median |yaw| 1.8–2.1°, both errors
  within 1° on 9–13 % of the decisions near a target; hit/shell 0.33–0.41 at 100–150 m.
- Candidate cause (§19): « sweep through the target and fire on the pass » is a local optimum
  of the event reward. Under 100 m a shot at 1–3° of true error hits 0.54–0.71 (0.5 returns
  the shell), the hit does not depend on gun motion at equal error, the trigger follows the
  true error. The still gun is never sampled (gun moving < 1° per decision: 2–4 % of armed
  decisions near a target at save 36, none at save 72) although the same trigger on a still,
  well-laid gun earns a kill reward of 32–45 per episode against 14–21.
- Evaluator run for this lead (§21): on the oracle's gun, Gaussian noise of σ 0.05 / 0.10 on
  today's linear rate command puts the median yaw error at 1.0° / 1.6° (0.2–0.5° without noise)
  and the share of decisions within 1° at 0.39 / 0.19 (0.67–0.82 without); through a cubic
  command the same noise leaves the gun as without noise (0.2–0.3°, 0.76–0.83). Run 570's σ on
  the turret axis: 0.30 at initialisation, 0.044 / 0.064 / 0.019 at saves 36 / 56 / 72 ⟹ with
  the linear command, exploring and holding the gun within 1° are incompatible.
- Not established: that a policy trained with the cubic response settles its gun. Save 72 keeps
  its swing at σ 0.019 (the over-gain is in the mean), and the shot on the pass stays paid
  under 100 m. Only a training decides (piece P5).
- Refuted or set aside on the way (same note): nearest-enemy potential, image resolution,
  exploration noise as the cause of the swing at inference (deterministic actions keep it),
  « not yet trained at far distances » (no tightening from save 36 to 72), one-frame lag of the
  model matrices as a cost for the policy.
- Prior decisions respected (`docs/decisions.md`): aim stays a velocity command (2026-09-24
  refuses the absolute position command and the stiffer motor); no reward term added
  (2026-11-07, 2026-11-09); not the coloured noise / σ cap removed on 2026-11-21; tanh-Gaussian
  distribution unchanged (2026-11-08).

## Design

Today the continuous action $a = \tanh(x) \in [-1, 1]^4$, $x \sim \mathcal N(\mu, \sigma)$, axes
(dir_x, dir_y, canon_x, canon_y), is copied into the joysticks by `TorchAction::to_actions()`
(`arenai_agent/src/agents/torch_types.cpp`): `right_joystick = {a_canon_x, a_canon_y}`. The
parts turn a joystick value $j$ into a rate: `TurretItem::apply_input` asks
$-j_x \cdot \omega_{max}$, `CanonItem::apply_input` asks $j_y \cdot \omega_{max}$ per physics
frame ($\omega_{max}$ = 6° per frame for the turret, 2.4° for the canon).

Proposed: on the two aim axes the joystick value becomes

$$j = r(a) = \mathrm{sign}(a)\,|a|^{p}, \qquad p = 3,$$

so the rate asked is $u = \omega_{max}\, r(a)$. $r$ is odd, monotone, $r(\pm 1) = \pm 1$ (top
speed unchanged), $r'(0) = 0$: a sampling noise $\sigma\varepsilon$ around a zero command moves
the gun by $\omega_{max}\sigma^3|\varepsilon|^3$ instead of $\omega_{max}\sigma|\varepsilon|$,
and the fine rates take a large part of the action range ($u$ = 0.3° per decision on the turret
⟷ $a$ = 0.26 instead of 0.017).

The response is part of the actuator, outside the policy: the distribution, the log-probability
$\log \pi(a \mid s)$, the entropy and every loss stay on $a$; no Jacobian term; no gradient flows
through $r$ (the policy gradient sees it only through the returns).

```mermaid
flowchart LR
    pol["policy: x ~ N(mu, sigma), a = tanh(x)"]
    logp["log pi(a|s), entropy, PPO / SAC losses"]
    resp["aim response r(a) = sign(a)|a|^3 — NEW, canon_x and canon_y only"]
    joy["user_input.right_joystick"]
    parts["TurretItem / CanonItem: rate = joystick x omega_max"]
    drive["user_input.left_joystick (dir_x, dir_y) — unchanged"]
    player["player gamepad / mouse — unchanged"]
    pol --> logp
    pol --> resp --> joy --> parts
    pol --> drive
    player --> joy
    classDef new fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef same fill:#F1EFE8,stroke:#5F5E5A,color:#444441
    class resp new
    class pol,logp,joy,parts,drive,player same
```

Legend: green = the new piece; grey = unchanged. Arrows = data flow of one decision; gradients
stop at `a` (the response and the environment are not differentiated).

Place of the response — candidates for piece P3, none validated:

- **D-A — in the agent's conversion** `TorchAction::to_actions()`: one place for the four
  agents, training, probes, match and the desktop game (all go through `act(...).to_actions()`);
  no signature changes; the player's controls and `arenai_model` untouched. `TorchAction` is a
  frozen contract for its fields (`docs/design_doctrine.md`): no field is added, the behaviour
  of `to_actions()` changes.
- **D-B — in the model's parts** (`TurretItem::apply_input`, `CanonItem::apply_input`): the
  player's turret gets the same curve (gamepad and mouse feel change) unless a response object
  is injected per tank type (constructors of `TurretItem`, `CanonItem`, `JoltTank`).

Consequences whatever the place: checkpoints trained before the change are no longer readable
by the new binary (same network, different meaning of two outputs) — no fallback, per the
doctrine; they are probed with a binary at their commit. The probe's and the match's oracles
write a wanted rate: they must write $r^{-1}$ of it (`arenai_agent/probe/probe.cpp`, the
acquire oracle of `probe/match.cpp` if D-B).

## Validated pieces

- Principle (2026-12-08, « Oui, rédige le plan »): a non-linear response on the gun command,
  judged by a training.
- **P1 — form and exponent** (2026-12-08, « p = 3, cubique »; alternative put: $p$ = 2):
  $r(a) = \mathrm{sign}(a)\,|a|^3$.
- **P2 — axes** (2026-12-08, « Lacet et site »; alternative put: yaw only): canon_x and canon_y;
  dir_x, dir_y and the buttons unchanged.
- **P3 — place** (2026-12-08, « A — conversion de l'agent »; alternative put: the model's
  parts), exact surface validated:
  - `arenai_agent/src/agents/torch_types.h`: unchanged (`struct TorchAction`, no field added,
    `std::vector<core::Action> to_actions() const;` same signature);
  - `arenai_agent/src/agents/torch_types.cpp`, anonymous namespace: `float aim_response(float action);`
    (one-line comment « aim response: fine rates around zero »);
  - `TorchAction::to_actions()`: `.right_joystick = {aim_response(cont[i][2]), aim_response(cont[i][3])}`;
  - `arenai_agent/probe/probe.cpp`: the oracle writes the inverse response of its rate.
  Consequence, not a choice: the four agents (`ppo`, `ppo_liquid`, `ppg`, `sac`), training,
  probes, match and desktop game all go through `to_actions()` — one behaviour for all (a
  per-agent switch would be a mode, I4). `arenai_model` and the player's controls untouched.
- **P5 — tactical training** (2026-12-08, « Oui, ce protocole »): hypothesis, single variable,
  reference, decision rule, stopping point and cost as written in **Evaluators** E5. The
  developer launches it.

## Open pieces

None.

## Steps

Ordered.

1. Commit the plan (`docs(plan)`).
2. Unit test first (`arenai_agent/tests`): the aim axes of `to_actions()` return $r(a)$ for $a \in \{-1, -0.5, 0, 0.26, 0.5, 1\}$; the drive axes and the buttons are
   unchanged.
3. `aim_response` and its two calls in `TorchAction::to_actions()` (`torch_types.cpp`).
4. Probe oracle (`arenai_agent/probe/probe.cpp`): write $r^{-1}$ of the wanted rate on the two
   aim axes. The acquire oracle of `probe/match.cpp` writes the joystick directly: unchanged.
5. Docs in the same commit: `docs/neural_architecture.md` (continuous actions: the aim response),
   `docs/ARCHITECTURE.md` if a flow or header changes, `docs/decisions.md` (one row), knowledge
   base `INDEX.md` (checkpoints before the commit need a binary at their commit).
6. Skill `final-check`.
7. Evaluators E1–E4, then hand the binary and the command of E5 to the developer.

## Evaluators

Written before the code (M1). Launches go through G7; E5 is the developer's (G4).

- **E1 — unit**: the test of step 2.
- **E2 — smoke** (disposable, scratchpad, a few minutes): a `ppo_liquid` training starts, no
  NaN, a save loads in the probe.
- **E3 — oracle unchanged**: new binary, 570 save 36 is not readable any more, so the oracle
  probe runs on the smoke save (the oracle overrides gun and trigger): side 500, 4 episodes,
  `--oracle --oracle_tolerance 1`: share of decisions with the nearest enemy within 1° on both
  axes and median gun motion per decision within ± 20 % of the oracle's on the old binary (late
  readings: compare with `save_36_side500_oracle_tol1` read by the same scripts). Outside ⟹ the
  inverse response of step 4 is wrong.
- **E4 — noise through the response**: same oracle probe with the smoke save's own sampled
  noise is not available without a diagnostic hook; instead the unit test of step 2 checks
  $|r(\sigma\varepsilon)|$ for σ = 0.05, $|\varepsilon|$ = 1: 0.000125 of full scale.
- **E5 — tactical training** (P5). Probes on true geometry (throw-away build of the new commit
  with the geometry on the true pose, as for 570), side 500, 8 episodes, at saves 19 and 36;
  reference 570 on the same instrument: save 36 gun yaw motion 2.45° per decision, both errors
  within 1° on 0.127, at 60–100 m; hit/shell 0.33 at 100–150 m. **Confirmed** at save 36: gun
  yaw motion < 1.2° per decision **and** both errors within 1° on > 0.25 of the decisions near
  a target at 60–100 m; then game match against 570 save 36 (skill `game-match`): a game
  outcome beyond the sds decides « better in game ». **Refuted**: motion ≥ 2° and within 1°
  ≤ 0.15 at save 36. Between ⟹ undecided, read save 56. Early stop: curriculum or hit
  collapsing against 570 at equal index (analysis by `analyze-run` at save 19).

## Out of scope

- The shot-dispersion lead (game mechanic), the one-frame lag of the model matrices (its own
  plan, draft), any reward change.
- Making old checkpoints readable by the new binary.
