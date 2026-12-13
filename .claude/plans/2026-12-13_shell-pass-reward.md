# Plan — reward on the shell's passing distance, read on the landed shell and at every decision

## Status

`validated`, 2026-12-13 (« Commiter le plan »; execution: « Arrêter ici » — a later session applies it).

- Decided by the developer (2026-12-13, typed). Their idea: « une sorte de cloche autour de chaque
  ennemi qui décroit avec la distance de l'obus par rapport à l'ennemi pour être négatif si l'obus
  est loin de tout (tir au hasard) », then « tu as mon idée, améliore là pour régler la visée »,
  then, after the replays below were shown with their partial verdict: « ok on l'essaie par un
  entraînement ». This typed line re-opens the lever that the pre-stated replay rules had left as
  « partial, not put as an option » (M6): recorded as the developer's imposition.
- Not decided: every piece below (G1 / G2 / G3), the tactical-training protocol (G4), and whether
  one run carries both parts or the first alone (G5, typed answer required).

## Why

Notes: `.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/probes/save_48_unfinished_lay.md`
(sections « Dense bell… », « The bell improved… »), 573 `probes/save_16.md`. Exports
`outputs/train_571_ppo_liquid/probes/save_{0,2,4}_side300*`, `save_48_side500_sto_feat`. Scratch
scripts of the session: `bell.py`, `bell_line.py`, `bell2.py`, `bell3.py`, `bell3b.py`, `calib.py`
— session scratchpad, not kept: every number needed is in the notes above and every formula below.

- Today's event reward: $3\,d_{dealt} + k - d_{recv} - D$; a hit pays 0.3 (chassis) or 0.6 (wheel,
  turret, canon) wherever it lands, a miss pays 0; a reward is non-zero on 0.012 of decisions.
  Under 100 m the reward of a shot is flat inside 2–3° of gun error; the gun rests ≈ 3° off its
  target (571 s48 deterministic: command null and side-blind under 3° on reachable targets).
- Replay, credit in se units (3 s critic-free return, 571 s48, 32 episodes), today → part 1 alone
  → parts 1 + 2 at 0.38 of the variance: firing near aligned +2.5 → +4.2 → +2.5; firing far within
  1° +3.2 → +5.7 → +2.6; firing far 2–5° off −0.5 → −2.0 → −1.3; firing at nothing +1.2 → −1.0 →
  −0.1; fine correction 60–100 m +2.4 → +1.9 → +3.6; fine correction 100–250 m −1.5 → 0.0 → +1.4.
- Mean value of a shot on the untrained save (571 save_0, hit / shell 0.071): today +0.034, part 1
  +0.023 (a flat floor of −0.1 gives −0.036 = the recorded extinction condition of runs 465, 471, 487).
- Measured trade-off: the per-decision term and the shell term share one advantage; at 0.84 of the
  variance the trigger credit is +0.9 / +1.0 (run 568's regime: reserve dumped), at 0 the aim has
  no term (run 570). Middle share never trained.
- Calibration on the trainer's own advantage (`calib.py`: GAE λ 0.95 with the run's critic, reward
  variance × 1.6 for part 1): scale 3 ⟹ share ≈ 0.45 on saves 0 / 4, ≈ 0.25 on save 48.
- Not established: any learning. Refuted on the way: flat miss cost (573 note), narrow bell with a
  flat floor for the aim, every shell-attached variant for the turret (8 variants).

## Design

Part 1 — per landed shell, replacing the damage pay of a hit:

$$R(d) = A\,e^{-d^2/2\sigma_1^2} - c\,\bigl(1 - e^{-d^2/2\sigma_2^2}\bigr)$$

$d$ (m) = distance from the centre of the enemy nearest to the shell to the shell's line of flight
(for a hit: the line through its last segment, not stopped by the hull); $A$ = 1, $\sigma_1$ = 2 m,
$c$ = 0.1, $\sigma_2$ = 15 m. Event reward of a decision: $\sum_k R(d_k) + k - d_{recv} - D$ (kill +1,
damage received × 1, death −1 unchanged). The critic learns this event return.

Part 2 — at every decision, on the shell that would be fired now, advantage only (existing path of
`AimPotentialShaping`, out of the GAE and of the critic):

$$\Phi = \max_{j \in S} e^{-(D_j\,\varepsilon_j)^2/2\sigma_p^2}, \qquad F_t = \gamma\,\Phi_{t+1}(1 - e_t) - \Phi_t, \qquad \hat A_t = \mathrm{norm}\bigl(\mathrm{GAE}_t + s\,F_t/\sigma_R\bigr)$$

$S$ = living enemies in line of sight, $D_j$ = range to $j$, $\varepsilon_j$ = angle between the gun
axis and the low ballistic firing solution to $j$ (rad), $\sigma_p$ = 2 m, $e_t$ = life end, $s$ =
`--aim_shaping_scale` (default 1 → 3), $\sigma_R$ the return sd. Replaces the knee profile of
`FiringSolution::aim_quality` and the nearest-enemy rule of `TrainTankEnvironment::aim_potentials`;
`AIM_POTENTIAL_SCALE` 0.3 disappears ($\Phi \in [0, 1]$).

```mermaid
flowchart LR
    shell["JoltEnemyTank: tracked shell lands"]
    detail["RewardDetail: one passing distance per landed shell"]
    bell["ShellPassReward (agent/core): R(d)"]
    event["event reward: sum R + kill - received - death"]
    critic["critic + GAE"]
    gun["TrainTankEnvironment::aim_potentials: gun line now, enemies in sight"]
    phi["FiringSolution: bell of the would-be passing distance"]
    shaping["AimPotentialShaping: s * (gamma * next - previous)"]
    adv["advantage of the policy (normalised)"]
    shell --> detail --> bell --> event --> critic --> adv
    gun --> phi --> shaping --> adv
    classDef kept fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    classDef changed fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class shell,event,critic,shaping,adv,gun kept
    class detail,bell,phi changed
```

Legend: green = created or changed by this plan; grey = existing, unchanged path. No network
change, no new gradient path: the two terms enter where the event reward and the aim shaping
already enter.

Shared surface (G1, `design-gate`): `model::RewardDetail` (`arenai_model/include/arenai_model/tank.h`;
users: `TrainTankEnvironment`, probes `probe.cpp`, `sigma_gradients.cpp`, `trigger_gradients.cpp`,
`match.cpp`, `JoltEnemyTank`). Designs:

- **A1** — add one field, keep `sum_miss_distance`:
  `std::vector<float> passing_distances;` (m, one per landed shell). Probes and the `miss` metric
  unchanged.
- **A2** — replace `sum_miss_distance` by the vector; `miss` and the probes' `group_miss` are
  recomputed from it and change meaning for hits (line distance to the centre instead of the hull
  surface, 3–7 m today).
- Discarded: the bell computed inside `JoltEnemyTank::get_reward` (training-only signal in
  `arenai_model`, I3); the training environment tracking shells itself (duplicates the tracker).

Not shared (no gate): `ShellPassReward` (new, `arenai_agent/src/core`, used by
`TrainTankEnvironment` only: constants private, `float operator()(float passing_distance) const`);
`FiringSolution` (one user); the composition inside `TrainTankEnvironment::step`.

## Validated pieces

- Principle: try the two-part reward by a training (2026-12-13, « ok on l'essaie par un
  entraînement »). Validates the principle only.
- **P1** (G3, 2026-12-13, « Elle remplace (Recommended) »): $\sum_k R(d_k)$ replaces the damage pay
  of a hit; kill +1, damage received × 1, death −1 unchanged. The double pay of the small parts
  disappears from the training reward.
- **P2** (G3, « Sommet 2 m, creux 15 m (Recommended) »): $A$ = 1, $\sigma_1$ = 2 m, $c$ = 0.1,
  $\sigma_2$ = 15 m; $d$ = passing distance of the shell's line of flight to the centre of the enemy
  nearest to its trajectory.
- **P3** (G3, « Le mieux visé en vue (Recommended) »): $\Phi$ = maximum over living enemies in line
  of sight; replaces the nearest-enemy rule of 2026-12-01.
- **P4** (G3, « 2 m (Recommended) »): $\sigma_p$ = 2 m.
- **P5** (G2, « 3 (Recommended) »): default `--aim_shaping_scale` 1 → 3 for `ppo`, `ppo_liquid`,
  `ppg`; `sac` keeps $r + F$ at scale 1. Provisional until the game validates its run (G4).
- **P6** (G1, « Ajouter un champ (Recommended) »), signature validated verbatim:
  `std::vector<float> passing_distances;` appended to `model::RewardDetail` after
  `sum_miss_distance`, comment `// m, line of flight to the nearest enemy centre, one per landed shell`;
  `sum_miss_distance`, the `miss` metric and the probes unchanged.
- **P7** (G4, « Valider le protocole »): reference run 571; early stop at 100–150 k (≈ 4 h) if
  `fire` < 0.05 shots/s with `hit` not rising; decision at save_32 (≈ 23 h) by a game match against
  571 save_32, rule of **Evaluators** E4.

## Open pieces

- **P8** (G5, typed in the chat, no button): one run with parts 1 + 2 against run 571 changes three
  things at once (shell reward, form of the per-decision term, its scale) and cannot attribute its
  result; isolating alternative = run A with `--aim_shaping_scale 0` (part 1 alone), then run B
  with the default. Same code either way: it decides the command handed to the developer, to be
  answered before that hand-over.
- Metrics (G2): none added; `r_hit` logs $\sum R$ per decision, `aim_p` logs the new $\Phi$ — both
  change meaning, never compared with earlier runs. Stated to the developer at plan validation.

## Steps

Ordered; filled in once the pieces are answered.

1. `RewardDetail` per P6; `JoltEnemyTank`: line-of-flight passing distance of each landed shell
   (private), unit test in `arenai_model/tests`.
2. `ShellPassReward` (`arenai_agent/src/core`) + tests (peak at 0, zero crossing, well depth,
   monotone); `TrainTankEnvironment::step` composes the event reward per P1.
3. `FiringSolution::aim_quality` per P4, `TrainTankEnvironment::aim_potentials` per P3,
   `AIM_POTENTIAL_SCALE` removed; tests of `tests_firing_solution.cpp` rewritten.
4. Default scale per P5 (`*_hyperparams.h`), `docs/USAGE.md` (default), `docs/neural_architecture.md`
   (advantage formula), `docs/ARCHITECTURE.md` if a class enters a diagram, `docs/decisions.md`
   (rows: imposition, pieces, metric meanings).
5. Skill `final-check`; evaluators.

## Evaluators

- **E1** tests green (`final-check`).
- **E2** known answer of the code against the replay: a deterministic probe is not possible on a
  571 checkpoint for the reward (reward is training-side), so — unit tests on the two shapes with
  the replay's values ($R$(0) = 1, $R$(3.75 m) ≈ 0.17, $R$(15 m) ≈ −0.039, $R$(30 m) ≈ −0.086;
  $\Phi$ = 1 laid, $e^{-1/2}$ at $D\varepsilon$ = 2 m).
- **E3** smoke (free, few minutes, scratchpad; needs GPU memory, i.e. no other training running):
  no NaN, `r_hit` and `aim_p` in range, a save written.
- **E4** tactical training (P7, the developer launches): reference run 571 (`b38d906d`, same code
  otherwise). Hypothesis: a graded, priced shell plus a per-decision bell at a middle share makes
  the policy hold its reserve and finish its lay. Early stop: CSV at 100–150 k, `fire` < 0.05
  shots/s with `hit` not rising ⟹ trigger extinguished, stop. Decision at save_32 (≈ 23 h), game
  match 8 matches per side, seeds 0–7, against 571 save_32 (dry at 30 s 0.51 / 0.60, armed within 5°
  of a target 0.18 ± 0.08 / 0.25, kills / tank 0.14 ± 0.10 / 0.48 ± 0.14, hit / shell 0.15 / 0.33 at
  sides 1000 / 500): confirmed iff dry at 30 s is lower at both sides beyond both sds and armed
  within 5° is higher at one side at least beyond both sds, kills / tank not lower; refuted iff
  neither moves beyond the sds or kills / tank fall beyond them; else undecided. Indicator at
  save_19: true-geometry probe, both errors within 1° at 60–100 / 100–150 m against 571 save_19.

## Out of scope

- The network (refused 2026-12-13); the shell economy; the hit / damage mechanics of the game
  itself (the desktop game's score and health are untouched: only the training reward changes).
- Separate or per-head credit (refused 2026-11-24, removed 2026-12-06): the shared advantage stays.
- The one-frame lag plan, the spawn (all guns north), the collision camera lead.
