# Aim potential: scale-free in angle, constant in distance

## Status

`validated` — 2026-11-30 (plan committed on the developer's « Commiter le plan »; execution left
to a later session: « Finir la session ici »).

Decided by the developer (2026-11-30, G3, one question per piece, answers below): pieces 1–5 of
the new potential. Trigger, verbatim: « il ne vise et tire pas de loin », « je me suis mis sur le
flanc d'un ennemis et celui-ci n'a même pas tourné la tourelle », « S'il pénalise autant de rater
de 1m à 100m de distance, que de 1m à 10m de distance, c'est pas bon ».

`in progress` — 2026-11-30: piece 6 answered at phase 3 (below).

Not decided: the tactical training (G4, piece 7).
The panorama end-to-end rework (resolution, CNN, vectorisation) is another Feature, not in this
plan.

## Why

Symptom (developer, game, run 561, 2026-11-30): no turret reaction to an enemy on the flank,
permanent turret sweep, no aiming or firing at range.

Structural facts read in the code at `bff34760` (`arenai_agent/src/core/train_environment.cpp`
`aim_potentials()`, `shell_trajectory.cpp` `hit_probability()`), closed form evaluated, no probe:

- Current potential $P = 0.3\,[1-\prod_i(1-p_i)]$, $p_i$ = product over lateral / vertical of
  $\Phi\big(\tfrac{h-m}{\sigma d}\big)-\Phi\big(\tfrac{-h-m}{\sigma d}\big)$, $h$ = 4 m / 2.4 m,
  $\sigma$ = 10°, $m$ = miss of the theoretical shell at closest approach, $d$ = distance.
- Peak of $P$ for a laid gun: 0.244 / 0.114 / 0.023 / 0.0060 / 0.0015 / 0.00038 at
  10 / 20 / 50 / 100 / 200 / 400 m ($p^{max}\approx 2h_{lat}h_{vert}/(\pi\sigma^2d^2) = 200/d^2$).
  A hit is 0.3: perfect aim at 400 m is worth 0.13 % of a hit, 640 times less than at 10 m.
- Angular profile (share of the peak, $d \ge 50$ m): 0.88 / 0.61 / 0.15 / 0.018 / 3e-4 / 1e-7 at
  5 / 10 / 20 / 30 / 45 / 90° off the axis: flat beyond ≈ 30°, and flat under ≈ 3°.
- The shape is already angular (scale $\sigma d$): a shell passing 1 m outside the tank edge keeps
  0.29 of the local peak at 10 m, 0.96 at 100 m, 0.997 at 400 m. The defect is the peak, not the
  scale.

Measurements carrying the direction:

- `.claude/knowledge/comparisons/2026-11-30_reward-landscape-557-558.md` (557 s14/s21, 558
  s14/s21, side 1000): one-step credit of closing the angle 0.13–0.35 under 100 m, 0.00–0.03
  beyond; 46–72 % of armed decisions on a flat return (enemy ≥ 100 m, ≥ 10° off).
- Run 561 (`…/runs/2026-11-30-08-14-20_ElMatador_train_561_ppo_liquid/run.md`): 557 + current
  potential; game s21 hit/shell 0.27 / 0.38 vs 0.17 / 0.29, on-target ×2; gun low again at s30
  (−24°) and s33 (−5°) with the product of axes.
- 557/558 shells fired under 3°: hit/shell 0.24–0.35 at 100–200 m, 0.09–0.23 at 200–400 m,
  0.09–0.22 beyond 400 m — an aligned far shot does not fall as $1/d^2$.
- `…/runs/2026-11-27-13-44-18_ElMatador_train_557_ppo_liquid/probes/seen_vs_stop.md` (557 s14):
  the panorama mask detects (AUC 0.94 / 0.93 / 0.85 / 0.78 at 0-60 / 60-100 / 100-200 /
  200-400 m), the cell drops it at range (0.61 / 0.45).

Counter-evidence and limits, kept in view:

- 555 s17 offline replay (run 555 `run.md`, 2026-11-26): a potential on the best-aligned enemy,
  linear on 180° or exp 20°, added to the reward in the single advantage: ρ ≤ 0.013 with the
  corrective gesture; limit of that measure: the gesture was scored against the nearest target
  while the potential followed the best-aligned one (different in 93–99 % of off-field cases).
- 546 s20 (Φ₂ credit) was not above 550 / 552 in game.
- Flank reaction on 561 is the developer's game observation; no probe covers it (557's probe
  stops at ±39.5°).
- No game effect of the new shape is established.

Refused levers not re-opened: separate aim credit (2026-11-24), supervised range (2026-11-28).

## Design

```mermaid
flowchart TB
    T["agent tank i<br/>gun pivot, gun axis"] --> LOS
    E["each living enemy j"] --> LOS{"line of sight<br/>i → j clear ?"}
    LOS -- no --> X["not counted"]
    LOS -- yes --> FS["firing solution u_ij<br/>launch direction that hits j"]
    FS --> ERR["Δyaw_ij, Δelev_ij<br/>gun axis vs u_ij"]
    ERR --> G["g_ij = ½ [ g(|Δyaw|) + g(|Δelev|) ]"]
    G --> MAX["P_i = 0.3 · max_j g_ij<br/>0 if nobody in sight"]
    MAX --> SH["AimPotentialShaping (unchanged)<br/>r' = r + γ P(s')(1−e) − P(s)"]
    SH --> ADV["single advantage (unchanged)"]

    classDef changed fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef kept fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    class LOS,FS,ERR,G,MAX changed
    class T,E,X,SH,ADV kept
```

Legend: purple = changed by this plan; grey = unchanged; diamond = test; arrows = data flow. No
gradient flows here: $P$ is a number added to the reward.

Formulas, per agent tank $i$ and state $s$:

```math
g(a) = 1 - \frac{\ln\big(\max(a,\theta_0)/\theta_0\big)}{\ln(\pi/\theta_0)},\qquad \theta_0 = 0.5°
```

```math
g_{ij} = \tfrac12\Big[g\big(|\Delta\psi_{ij}|\big) + g\big(|\Delta\varphi_{ij}|\big)\Big],\qquad
P_i(s) = 0.3 \cdot \max_{j \in S_i(s)} g_{ij},\quad P_i(s) = 0 \text{ if } S_i(s)=\emptyset
```

- $a$: an angular error in radians, $a \in [0, \pi]$.
- $\theta_0$: floor of the profile, the angular half-width of a tank (4 m) at 400 m; under it
  $g = 1$.
- $S_i(s)$: living enemies in line of sight of tank $i$, any distance — the `in_sight` ray of
  `TrainTankEnvironment::enemy_sightings` (from the gun pivot raised by
  `PANORAMA_CAMERA_HEIGHT`, starting `OWN_TANK_CLEARANCE` out, to the same point of the enemy,
  hit within `SIGHT_TOLERANCE`), without its panorama vertical-field condition.
- $u_{ij}$: unit launch direction of the low ballistic solution from the gun pivot to enemy $j$'s
  chassis origin at speed $v$ = `SHELL_SPEED` 250 m/s, gravity $g$ = 9.8: with $x$ the horizontal
  distance and $y$ the height difference,
  $\tan\varphi^\ast = \dfrac{v^2 - \sqrt{v^4 - g\,(g x^2 + 2 y v^2)}}{g x}$, heading
  $\psi^\ast = \operatorname{atan2}(\Delta x, \Delta z)$. Negative discriminant or $x = 0$ ⟹
  $g_{ij} = 0$, equivalent to not counted under the max (range 6.4 km, never in the arena). The 10 m `MUZZLE_OFFSET` is treated as part of the path
  (drop over it: 8 mm).
- $\Delta\psi_{ij}$: heading of the gun axis minus $\psi^\ast$, wrapped to $[-\pi, \pi]$;
  $\Delta\varphi_{ij}$: pitch of the gun axis minus $\varphi^\ast$.
- 0.3 = `AIM_POTENTIAL_SCALE`, unchanged (the reward of a hit).
- Shaping unchanged: $r' = r + \gamma P(s')(1-e) - P(s)$, $e$ = done ∨ truncated, in
  `AimPotentialShaping`; single advantage, one ratio, one KL stop; all four agents.

Reference values: laid gun 0.3 at any distance; yaw 90° off, elevation laid:
$0.3\cdot\tfrac12(0.118+1) = 0.168$; halving the yaw error adds
$0.3\cdot\tfrac12\cdot\ln 2/\ln 360 = 0.0177$ at any scale between 180° and 0.5°.

Known consequences, accepted by the answers: a far target on the axis outranks a near one 40°
off; an enemy in sight at 900 m counts as a near one; half credit for a gun at firing height with
no target in front; $P$ jumps when a line of sight opens or closes (as today with `is_clear`).

Surfaces touched:

- `TrainTankEnvironment::aim_potentials()` (`arenai_agent/src/core/train_environment.h:86`):
  signature unchanged, `std::vector<float> aim_potentials();`.
  Callers: `arenai_agent/src/train.cpp:191,211` (shaping reset / step), probe below.
- `ShellTrajectory` (`arenai_agent/src/core/shell_trajectory.h`, used by `train_environment.cpp`
  and `tests_shell_trajectory.cpp`): deleted with its tests, replaced by `FiringSolution` (piece 6).
- `TrainTankEnvironment`: new private `bool in_sight(const glm::vec3 &eye, const glm::vec3 &target)
  const;` (piece 6), used by `enemy_sightings()` and `aim_potentials()`.
- `AIM_DISPERSION`, `NEGLIGIBLE_HIT_PROBABILITY` (`train_environment.cpp`): removed.
- Probe: `arenai_agent/probe/probe.cpp:436,529` exports `aim_potentials()`; same column, new
  meaning.

## Validated pieces

1. **Amplitude** — constant peak: every enemy's term is in $[0,1]$ with peak 1 at any distance.
   Developer, 2026-11-30: « Pic constant ».
2. **Profile** — logarithmic with constant floor $\theta_0 = 0.5°$. Developer, 2026-11-30:
   « Log, θ0 = 0,5° ». Set aside: floor at the target's angular size, linear on 180°, Gaussian 10°.
3. **Axes** — mean of the yaw and elevation terms. Developer, 2026-11-30: « Moyenne des deux
   axes ». Re-opens the product chosen 2026-11-30 (`docs/decisions.md`) on new evidence: gun low
   again at 561 s30 / s33 with the product. Set aside: product, single great-circle angle.
4. **Aggregation** — maximum over counted enemies. Developer, 2026-11-30: « Maximum ». Set aside:
   noisy-or.
5. **Enemies counted** — living, in line of sight, any distance. Developer, 2026-11-30: « En vue,
   toute distance ». Set aside: sight and under 400 m, all living enemies.
6. **Geometry design (G1)** — developer, 2026-11-30: « FiringSolution(pivot, cible) » and
   « Méthode privée ». New value type `arenai_agent/src/core/firing_solution.h`:
   `FiringSolution(const glm::vec3 &pivot, const glm::vec3 &target);` (m, world; speed and
   gravity from `model::SHELL_SPEED`, `model::GRAVITY`) and
   `float aim_quality(const glm::vec3 &axis) const;` returning $g_{ij}$ in $[0,1]$ for a unit
   world gun axis, 0 when out of range or $x = 0$. `ShellTrajectory`, its .cpp and
   `tests_shell_trajectory.cpp` deleted; tests in `tests_firing_solution.cpp`. Line of sight:
   private `bool in_sight(const glm::vec3 &eye, const glm::vec3 &target) const;` of
   `TrainTankEnvironment` over its `physic_engine` member, shared by `enemy_sightings()` and
   `aim_potentials()`. Set aside: speed injected in the constructor, `ShellTrajectory` kept,
   free function in the .cpp, duplicated ray.

## Open pieces

7. **Tactical training (G4)** — asked once the binary exists; the developer launches it. Draft of
   the question: hypothesis = the potential's $1/d^2$ peak and ±30° cone cause the missing far
   aim and flank reaction; variable = potential shape only (pieces 1–5); reference = run 561
   (`bff34760`, one seed); decision rule to propose on game matches (sides 1000 / 500, 8 matches,
   seeds 0–7, s14 / s21 / s33): hits and armed-on-target share beyond 100 m and kills/tank above
   561 beyond both sds without more living tanks dry at 10 s / 30 s; stopping point s33; cost ≈
   561's wall-clock. Decision rule and stopping point are the developer's.

## Steps

1. Verify the code facts of **Design** against the tree (gun pivot and axis from
   `get_canon()->get_model_matrix()`, elevation sign, `PANORAMA_CAMERA_HEIGHT`, `ray_cast`).
2. Piece 6 through `design-gate`; record the answer here; commit the plan change.
3. Geometry type per piece 6 in `arenai_agent/src/core/`; GoogleTest in
   `arenai_agent/tests/src/tests_core/` (evaluator E1). Remove what loses its caller.
4. `TrainTankEnvironment::aim_potentials()`: line-of-sight set, max of $g_{ij}$, scale 0.3; remove
   `AIM_DISPERSION`, `NEGLIGIBLE_HIT_PROBABILITY`. Verification: E1, plus a smoke run of a few
   minutes into the scratchpad (no NaN, `aim_p` in $[0, 0.3]$).
5. Docs: `docs/decisions.md` row (new shape, the five answers, product of axes replaced);
   `grep -n "hit.probab\|ShellTrajectory\|potential" docs/*.md` and update what describes the old
   shape.
6. Skill `final-check`.
7. Evaluator E2, then piece 7 (G4) and hand the binary and command to the developer.

## Evaluators

- **E1 — structural, unit tests on synthetic geometry** (seconds). Laid gun: $P = 0.3$ at 10 m and
  at 400 m; yaw 90°, elevation laid: 0.168; yaw 40° → 20° and 2° → 1° add the same 0.0177; two
  enemies: the better one alone sets $P$; enemy behind an obstacle not counted; nobody in sight:
  0. Decision: all hold, or the code is wrong.
- **E2 — offline replay, credit of the gesture** (to time on one episode first; expected minutes).
  Population: armed decisions of a stochastic probe of 561 s33 with `--sightings` (train rules,
  side 1000, 4 episodes; binary at `bff34760`). Metric: correlation of $-\Delta|\Delta\psi|$
  toward the counted enemy of best $g$ with $\gamma P' - P$, old potential (exported column) vs
  new (recomputed), by distance band < 100 / 100–200 / 200–400 / > 400 m × bearing band < 30° /
  30–90° / > 90°. Prediction if the shape does what it claims: new ≥ 0.3 in every band, old
  0.00–0.03 beyond 100 m and beyond 30°. If a band stays < 0.1: the profile fails there, back to
  pieces 2–4. Noise floor: bootstrap over tank-episodes (as `reward_landscape.py`). Limits: 561's
  on-policy states; credit of the potential alone, not of the full GAE advantage; elevation term
  only if the export carries the gun pitch. Run only when the developer lifts « pas de sonde ou
  autre test/bench pour l'instant » (2026-11-30).
- **Game** — only a training decides (M7): piece 7.

`aim_p` (CSV) and the probe's potential column change meaning at this commit: never compared
across it.

## Out of scope

- Panorama end-to-end (resolution, CNN, vectorisation, removal of the mask loss): separate
  Feature and separate run; in the same run as this plan the effect would not be attributable.
- `AIM_POTENTIAL_SCALE`, the event reward, the shell economy.
- Trigger oscillation of 561 (s30 collapse, s33 recovery).
- Any distance preference between targets.
