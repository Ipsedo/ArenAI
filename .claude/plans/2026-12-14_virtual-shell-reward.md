# Plan — virtual shell bell at every decision, replacing the aim potential shaping

## Status

`validated`, 2026-12-14 (« Commiter le plan »). Supersedes `2026-12-13_shell-pass-reward.md` (its code shipped in `c0b7920c` and run 574
was launched from it; its open steps E3 / P8 are moot) — that file is deleted in the commit of this plan.

- Developer's idea (2026-12-14, typed): « et si on calcule le reward de cloche a chaque frame comme si on simulait
  un tir ? Avec un facteur plus important quand le tir est effectif par rapport a quand il est simulé », then
  « A mon avis c'est LA solution », then « oui go pour le plan ».
- Not decided: G5 typed imposition (several changes vs 574 in one run), G4 protocol.

## Why

- Symptoms on run 574 (`c0b7920c`, kdir `.claude/knowledge/runs/2026-12-13-21-52-42_ElMatador_train_574_ppo_liquid/`):
  opening salvo (save_9 emptied by 10 s 0.555), trigger not selective (near-aligned p_fire 0.48 vs off-axis 0.21,
  s11), gun resting 2–3 deg off, no hit gain beyond 150 m, panorama not read, idle player never hit (s11, 0 impacts
  in 16 matches). Notes `probes/save_{9,11}.md`, `matches/save_{9,11}.md`, `probes/limit_dense_credit.md`.
- Replays on exports could not detect aim-gesture credit under any reward (`limit_dense_credit.md`).
- Turret bench (`.claude/skills/rl-hypothesis/scripts/turret_bench.py`, note
  `.claude/knowledge/comparisons/2026-12-14_turret_bench_rewards.md`): with the game's crowd it fires like 574 and the
  574 replica aims (within 1 deg 0.40 vs 0.07 today), but no bench version reproduces the reserve dump (emptied by
  10 s 0.02–0.11 vs 0.35–0.55 in game) ⟹ the bench cannot judge this reward; only a game training can.
- Prior knowledge: a dense per-decision aim term carrying 0.86–0.90 of Var(advantage) (run 568, potential shaping
  c 100) came with a dumped reserve (`docs/decisions.md` 2026-12-06). Different form (potential in the advantage,
  not a reward in the critic's return), but the share of the virtual term is the quantity to watch (E3).

## Design

Reward of decision $t$ for tank $i$ (replaces the 574 reward and removes the aim potential shaping):

$$r_t = w\,R(m_t) + \sum_{k \in L_t} \bigl(R(d_k) + h_k\bigr) + K_t - E_t - M_t$$

$$R(x) = e^{-x^2/8} - 0.1\,\bigl(1 - e^{-x^2/450}\bigr), \qquad m_t = \min_{j \in S_t} D_j\,\varepsilon_j \quad (m_t = \infty,\ R = -0.1 \text{ if } S_t = \emptyset)$$

- $w$ = 0.01, private constant (a real shell weighs $1/w$ = 100 virtual ones).
- $m_t$ (m) = miss of a shell fired now: $S_t$ living enemies in line of sight (`in_sight`), $D_j$ range to $j$,
  $\varepsilon_j$ angle (rad) between the gun axis and the low ballistic firing solution to $j$ (existing
  `FiringSolution` geometry, read at the end of the decision).
- $L_t$ landed shells of the decision; $d_k$ passing distance (unchanged, `RewardDetail::passing_distances`);
  $R$ = existing `ShellPassReward`, same function for the virtual and the real shell.
- $h_k$ = damage pay of a hit (model `detail.hit`: 0.3 chassis, 0.6 wheel / turret / canon), **restored**:
  the `- reward_details[i].hit` of `TrainTankEnvironment::step` disappears.
- $K_t$ kill +1, $E_t$ damage received, $M_t$ death −1: unchanged.
- Advantage: $\hat A_t = \mathrm{norm}(\mathrm{GAE}_t)$; critic learns the full return. No network change.

```mermaid
flowchart LR
    gun["gun axis now, enemies in sight"] --> miss["FiringSolution: miss m (m)"] --> vbell["w * R(m)"]
    shell["landed shell: passing distance d"] --> rbell["R(d)"]
    hit["hit damage pay h"]
    ev["kill, received, death"]
    vbell --> r["reward r_t"]
    rbell --> r
    hit --> r
    ev --> r
    r --> gae["critic + GAE"] --> adv["normalised advantage"]
    shaping["AimPotentialShaping c F (removed)"] -.-x adv
    classDef new fill:#E1F5EE,stroke:#0F6E56
    classDef kept fill:#F1EFE8,stroke:#5F5E5A
    classDef gone fill:#FCEBEB,stroke:#A32D2D
    class gun,miss,vbell,hit new
    class shell,rbell,ev,r,gae,adv kept
    class shaping gone
```

Legend: green = new or restored; grey = unchanged; red = removed.

Shared surfaces (G1, validated, signatures verbatim):

```cpp
// step_collector.h
virtual void on_transition(
    const torch::Tensor &rewards, const torch::Tensor &done,
    const torch::Tensor &truncated) = 0;

// ppo_objective.h
struct ValueTargets {            // ex ShapedAdvantages
    torch::Tensor advantages;    // [T, nb_tanks, 1] normalised GAE
    torch::Tensor returns;       // [T, nb_tanks, 1]
};
ValueTargets value_targets(
    const torch::Tensor &advantages, const torch::Tensor &values,
    const torch::Tensor &valids);

// torch_factory.h : get_aim_potential_shaping() removed
// core/aim_potential_shaping.{h,cpp} removed
// hyperparams: aim_shaping_scale removed (ppo, ppo_liquid, ppg, sac)
```

`TrainTankEnvironment::aim_potentials()` removed; probe column `aim_p` removed without replacement.
Not shared (no gate): `FiringSolution::aim_quality` → `float miss(const glm::vec3 &axis) const` (m, infinity
without a solution; one user); a private `std::vector<float> virtual_shell_misses()` in `TrainTankEnvironment`;
the composition inside `step`.

## Validated pieces

- Principle: try the virtual-shell reward by a training (2026-12-14, « oui go pour le plan »).
- **V1** (G3, « Cloche + dégâts »): the damage pay of a hit comes back alongside the real shell's bell.
- **V2** (G3, « w = 0,01 (réel ×100) »): $w$ = 0.01.
- **V3** (G3, « Retiré, remplacé »): the virtual shell replaces the aim potential shaping.
- **V4** (G3, « Tous gardés »): kill +1, damage received, death −1 kept.
- **V5** (G3, « −0,1 × w »): no enemy in sight ⟹ $w\,R(\infty) = -0.1\,w$ per decision.
- **V6** (G2, « Supprimé du code »): the shaping mechanism and `--aim_shaping_scale` removed for ppo, ppo_liquid,
  ppg, sac (sac loses its $r + F$).
- **V7** (G2, « Constante »): $w$ is a private constant, no CLI option.
- **V8** (G1, « Suppression nette »): signatures above.
- **V9** (G1, « Colonne supprimée »): `aim_potentials()` and probe column `aim_p` removed.

## Open pieces

- **G5** (typed in the chat, no button): against 574 the run changes three things at once (virtual shell added,
  potential shaping removed, hit pay restored); a result cannot be attributed to one of them. Isolating
  alternative: three runs, one change each, ≈ 3 × 23 h. Proceed with one run only on the developer's typed
  imposition, recorded here and in the run's `analysis.md`.
- **G4** protocol (E4), asked at the hand-over.
- Metrics (G2): none added; `aim_p` disappears from the CSV; `r_hit` keeps $\sum R(d_k)$ (without $h_k$).

## Steps

1. `FiringSolution::miss`; private `virtual_shell_misses()`; `step` adds $w\,R(m)$ per living tank and drops the
   `- hit` subtraction; remove `aim_potentials()`. Tests: `tests_firing_solution`, `tests_reward`.
2. Remove `AimPotentialShaping` (+ test), `get_aim_potential_shaping()` from `TorchFactory` and the four factories,
   `aim_shaping_scale` from the four hyperparams and CLI fields, the `aim_shaping` argument from the collectors,
   rollout buffers (`aim_shapings`) and trainers; `shaped_advantages` → `value_targets` (+ tests); `train.cpp`.
3. Probes: `probe.cpp` drops `aim_p`; `panorama_gradients.cpp` follows the trainer (normalised GAE).
4. Docs: `docs/USAGE.md` (option removed), `docs/ARCHITECTURE.md` (flows, class diagrams), `docs/decisions.md`
   (rows: virtual shell, shaping removed, hit pay restored; 574's scale-3 row `replaced`).
5. `final-check`; E2; E3 smoke; hand the command over (E4).

## Evaluators

- **E1** `final-check` green.
- **E2** unit known answers: `miss` = $D\varepsilon$ (laid ⟹ 0, 1 deg at 100 m ⟹ 1.745 m); per-decision reward
  with no enemy in sight = −0.001; a hit pays $R(d) + h$.
- **E3** smoke (scratchpad, few minutes, no other training on the GPU): no NaN, a save written; share of the
  virtual term in Var(reward) logged once by hand from the smoke CSV, reported before the hand-over.
- **E4** tactical training (G4, the developer launches): reference 574 (`c0b7920c`). Hypothesis: the virtual shell
  at every decision makes the policy lay finely and hold its reserve. Early stop at 100–150 k: `fire` < 0.05
  shots/s with `hit` not rising. Decision at the save nearest 297 k (574 save_11), game match side 500 + 1000,
  8 matches per side, seeds 0–7, against 574 save_11: confirmed iff dry at 30 s lower, gun within 1 deg of a
  target higher, impacts on the idle player > 0, hit / shell beyond 150 m higher, all beyond both sds, kills /
  tank not lower; refuted iff none moves beyond the sds or kills / tank fall beyond them; else undecided.

## Out of scope

- The network; the shell economy; the game's own score and health.
- Separate or per-head credit (refused 2026-11-24, removed 2026-12-06).
- The turret bench (cannot reproduce the dump).
