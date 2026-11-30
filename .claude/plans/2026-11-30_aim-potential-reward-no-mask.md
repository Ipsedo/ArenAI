# Plan — hit-probability potential in the reward, aim-mask supervision removed

## Status

`validated` (second phase: flattened 7-block vision, pieces P9-P11 answered; steps 7-10 to execute), 2026-11-30. First phase (4-block CNN + spatial softmax, no
supervision) applied in `8be10f68`, tested by run 560 and failed in game (see **Why**, « Run 560 »). The developer: « Le CNN panoramique et le aim mask ça résoud quelques trucs mais ça cache un
problème de modélisation dans le reward […] avec juste le panoramique et limite sans le aim mask ça devrait converger
si le reward était plus informatif. Diagnostique le reward, propose moi des solutions, et selon ça on les testera en
virant le aim mask ». Answers of 2026-11-30 (`AskUserQuestion`, principle only): reward family = « A. Potentiel P »;
network of the test = « 4 blocs + softmax, sans supervision ».
Not decided: every line of **Open pieces**. `.claude/plans/2026-11-27_view-aim-mask.md` is still tracked
`in progress`; this plan removes what it added as supervision — its fate is asked in phase 2.

## Why

Note: `.claude/knowledge/comparisons/2026-11-30_reward-landscape-557-558.md`; script
`.claude/skills/rl-hypothesis/scripts/reward_landscape.py <probe prefix>`; exports
`outputs/train_557_ppo_liquid/probes/save_{14,21}_side1000*`, `outputs/train_558_ppo_liquid/probes/save_{14,21}_side1000*`
(train rules, 32 tanks, 4 episodes, side 1000).

- Reward (tree `18b477e0`): +0.3 per hit (3 × damage fraction), +1 kill, −0.1 per hit received, −1 death, −0.25 at
  empty reserve (curriculum only). Nonzero on 0.7-2.2 % of decisions.
- Return over 5 s by cell (gun-axis error × range): contrast ≈ 2.5 (std ≈ 2.3) below 100 m, flat within se
  (+0.00 to +0.04 ± 0.02) on 46-72 % of armed decisions (enemy ≥ 100 m and ≥ 10° off). Enemy < 100 m: 5-8 % of armed
  decisions at side 1000, 15 % at side 550.
- One-step credit of closing the angle (corr of −Δangle with γV′−V): 0.13-0.35 below 100 m, 0.00-0.03 beyond, in
  557 s21 (no aim mask) and 558 s14 (aim mask) alike ⟹ the aim mask changes perception, not the credit.
- Far shots sit at the shell-price break-even: p* = π / (r_hit + 2π) ≈ 0.07-0.12 (π 0.035-0.075, r_hit ≈ 0.45), far
  hit/shell 0.02-0.14 (557), 0.08-0.22 (558 s14), 0.08-0.12 (558 s21).
- Refuted as causes: reward delay (hits land in 1-11 decisions, (γλ)^k ≥ 0.52); variance of suffered damage and
  death (≤ 24 % of E[r²]).
- Prior measurement, `.claude/knowledge/comparisons/2026-11-21_hit-probability-potential-offline.md` (541 / 543):
  one-step ρ of a hit-probability potential with the corrective yaw gesture 0.05-0.18, events 0.00-0.01; summed with
  the event GAE at weight 1: 0.03-0.085; elevation needs its own term (0.11-0.15 alone, 0.06 when multiplied with
  yaw); a wider dispersion carries further (100-300 m: σ 10° 0.05-0.18, σ 1.6° 0.02-0.07); no signal toward an
  out-of-field enemy (that is the panorama's job).
- Prior decisions binding this plan (`docs/decisions.md`): aim potential Φ removed 2026-11-22; separate aim credit on
  Φ refused 2026-11-24 (not re-opened here: single advantage, one ratio, one KL stop); dense shaping removed 2026-07;
  training-only signal in `arenai_model` refused 2026-08-17. Re-opening evidence stated to the developer: the three
  in-reward potential trials (472, 473, 507) predate the image-lag fix (2026-11-19) and the gun laying; the credit
  beyond 100 m is null with the aim mask too. Counter-evidence stated: in game, 546 s20 (Φ₂ credit) was not above
  550 / 552.

- Run 560 (`8be10f68`, 4-block CNN + spatial softmax without supervision + potential): CSV at 385 k
  (`.claude/knowledge/runs/2026-11-30-01-16-21_ElMatador_train_560_ppo_liquid/analysis.md`) curriculum stuck at D 650
  ≥ 104 k (557/558 left at 281 k), hit 0.10 vs 0.22 / 0.18 at D 650; game s11/s14 (`…/matches/save_14.md`, sides
  1000 / 500, 8 matches): hit/shell s14 0.09 / 0.17 vs 557 s14 0.18 / 0.30 and 558 s14 0.24 / 0.32, kills/tank
  0.06 / 0.17 vs 0.18 / 0.39, armed < 5° of a target 0.05 / 0.10, matches ending all_dry 6/8 and 8/8. Confounded
  (vision and reward both differ from 557). The main view reaches the trunk as 3 unsupervised numbers
  ($\bar x, \bar y, \tanh(\max/4)$); the spatial softmax on a PG-only CNN was already removed once (553,
  `docs/decisions.md` 2026-11-25).

## Design

### Second phase — flattened 7-block vision, potential kept

```mermaid
flowchart LR
    V[main view uint8] --> C7["ConvolutionNetwork: 7 × (conv 3×3 s2, GroupNorm, SiLU)"]
    C7 --> F[flatten]
    F --> T[trunk input, with panorama and sensors]
    T --> PI[actor]
    T --> CR[critic]
    PG[policy / value gradient] -.-> C7
    R["r' = r + γ P' (1 − e) − P"] --> GAE[single advantage]
    GAE --> PI
    AM[AimMaskNetwork: 4 blocks, 1×1 logits, spatial softmax]:::removed
    classDef removed stroke-dasharray: 5 5
```

Legend: solid = data flow of the second phase; dotted arrow = gradient into the vision CNN (policy, value or $Q$ loss
only, no auxiliary loss); dashed box = removed encoder. The reward path is unchanged from the first phase.

- Vision encoder = exactly run 557's (`25164f86`): `ConvolutionNetwork` (`networks/vision.{h,cpp}` as deleted by
  `1279d109`), output $128 \cdot w_7 h_7$ flat, `init_hidden_weights` applied; defaults `vision_channels`
  $[[3,16],[16,32],[32,64],[64,128],[128,128],[128,128],[128,128]]$, `group_norm_nums` $[2,4,8,16,16,16,16]$ in
  the four `*_hyperparams.h`. `AimMaskNetwork` (`networks/aim_mask.*`, `tests_aim_mask.cpp`) leaves. Owners touched:
  `StateEncoder`, `Actor` (`actor.*`), `LiquidActor`, `ValueFunction`, `LiquidCritic`; probe
  `sigma_gradients.cpp` critic features become the flat CNN output.
- Single variable vs 557: the potential (agent code identical to 557 otherwise: the drive/aim cell split was reverted in `e9e59ac9`;
  re-checked by `git diff 25164f86` at step 8). Single variable vs 560: the vision encoder.

### First phase — potential, aim-mask supervision removed (applied)

```mermaid
flowchart LR
    subgraph env [TrainTankEnvironment.step]
        G[tank and enemy poses] --> P0["P(s_t)"]
        G --> P1["P(s_t+1)"]
        E[events: hit, kill, received, death, empty] --> R
        P0 --> R["r' = r + γ P(s_t+1)(1 − end) − P(s_t)"]
        P1 --> R
    end
    R --> B[rollout buffer]
    B --> C[critic: learns V − P]
    B --> A[single GAE advantage]
    A --> PI[actor: one ratio, one KL stop]
    V[main view] --> CNN[4-block CNN + 1×1 logits]
    CNN --> SS[spatial softmax, 3 values]
    SS --> PI
    SS --> C
    L[aim-mask BCE loss and labels]:::removed -.-x CNN
    classDef removed stroke-dasharray: 5 5
```

Legend: solid boxes and arrows = data flow kept or added; dashed box and crossed dashed arrow = the supervision
removed by this plan; no gradient flows through the reward path (P is a number computed from simulator poses).

- Shaped reward: $r'_t = r_t + \gamma\,P(s_{t+1})\,(1-e_t) - P(s_t)$, with $r_t$ the event reward, $\gamma$ the agent
  discount (0.998), $e_t = \mathrm{done}_t \lor \mathrm{truncated}_t$ (death, empty-reserve truncation: the GAE cut,
  where the next value is zeroed; at the time limit the critic bootstraps $V'(s_T)$, so $\gamma P(s_T)$ stays), $P$ the
  potential. Then $r'_t + \gamma V'(s_{t+1})(1-e_t) = r_t + \gamma V(s_{t+1})(1-e_t) - P(s_t)$ with $V' = V - P$, exact
  everywhere. Telescoping: a life ending on a cut gives $\sum_t\gamma^t(r'_t - r_t) = -P(s_0)$; a life ending at the
  time limit $T$ gives $\gamma^{T}P(s_T) - P(s_0)$.
- Potential (P1-P4 validated): $P(s) = c\,\big[1-\prod_i\big(1-p_i^{yaw}\,p_i^{elev}\big)\big]$ over the living
  enemies $i$ whose theoretical trajectory is not cut by the terrain ($p_i = 0$ otherwise), $c = 0.3$,
  $p_i^{yaw} = \Phi_N\big(\tfrac{w-m_i^{lat}}{\sigma d_i}\big)-\Phi_N\big(\tfrac{-w-m_i^{lat}}{\sigma d_i}\big)$,
  $p_i^{elev}$ the same with $h$ and $m_i^{vert}$; $\Phi_N$ the standard normal distribution function,
  $\sigma = 10°$ (radians in the formula), $d_i$ the range, $m_i^{lat}$ / $m_i^{vert}$ the lateral / vertical miss of
  the theoretical shell at its closest approach to enemy $i$, $w$ / $h$ the half-width / half-height of a tank:
  $w = 4$ m (`TANK_HALF_LENGTH`, between the 3.4 m half-width and 4.7 m half-length of the scaled meshes),
  $h = 2.4$ m (wheel bottom −2.24 m to turret top +2.65 m around the chassis origin).
- Aim mask: `AimMaskNetwork` keeps its 4-block CNN, its 1×1 `to_logits` and its spatial softmax; the BCE
  (`aim_mask_loss`), the label pipeline (`core/aim_mask_labels.*`, `view_sightings` use in `train.cpp`, the
  `aim_mask_labels` / `aim_mask_weights` tensors of collectors, buffers and trainers) and the two CSV metrics
  `aim_mask_loss_actor` / `aim_mask_loss_critic` leave.
- Shared surfaces touched: the P5 signatures under **Validated pieces**; collectors (`on_aim_mask`), `*InputStep` /
  `*Rollout` structs and trainers of the four agents losing the aim-mask label and weight tensors (removal only).

## Validated pieces

- 2026-11-30, G3 principle: reward family = potential on the hit probability of the theoretical shell, in the single
  advantage (« A. Potentiel P »).
- 2026-11-30, G2 principle: test network = 4-block CNN + spatial softmax without supervision
  (« 4 blocs + softmax, sans supervision »).

- 2026-11-30, P1 (G3) axes: « Produit (vraie probabilité) » — per enemy $p_i = p_i^{yaw} p_i^{elev}$. Chosen against
  the recommended sum, knowing the 2026-11-21 measurement (product: yaw ρ ≤ 0.03 below 100 m, elevation 0.06 vs
  0.11-0.15 alone) ⟹ E2 reads each axis separately.
- 2026-11-30, P2 (G3) dispersion: « σ fixe large, 10° ».
- 2026-11-30, P3 (G3) enemies: « Trajectoire dégagée seulement » — cost of the trajectory test measured at the smoke.
- 2026-11-30, P4 (G3) scale: « c = 0,3, le reward d'un touché ».
- 2026-11-30, P5 (G1, `design-gate`): « Collaborateur de fabrique ». Signatures, verbatim:
  ```cpp
  // core/aim_potential_shaping.h
  class AimPotentialShaping {
  public:
      explicit AimPotentialShaping(float gamma);

      // [N] potentials of the episode's first state
      void reset(const torch::Tensor &potentials);

      // [N] each; returns rewards + gamma * next * (1 - end) - previous
      torch::Tensor shape(
          const torch::Tensor &rewards, const torch::Tensor &life_ends,
          const torch::Tensor &next_potentials);
  };

  // core/train_environment.h
  // hit probability of each tank's theoretical shell, 0 for a dead tank
  std::vector<float> aim_potentials();

  // agents/torch_factory.h
  virtual std::shared_ptr<AimPotentialShaping> get_aim_potential_shaping() = 0;
  ```
  Mirror of `PanoramaMaskLearner` (factory builds it with its γ, `train.cpp` hands it a product of the environment).
  Probes keep event rewards; CSV `r` stays the event reward. Discarded: environment decorator (forwarding layer),
  shaping inside the four collectors / buffers (`TorchStep` frozen, four siblings for one computation), γ in the
  environment constructor (6 construction sites, γ accessor on the factories, probe rewards shaped).
- 2026-11-30, P6 (G2): « Les quatre agents » — BCE, labels and `aim_mask_loss_*` metrics leave ppo, ppo_liquid, ppg, sac.
- 2026-11-30, $e_t$ (G3, phase 3): « done ∨ truncated » — the plan's « time limit » ends were inconsistent with the
  time-limit bootstrap (bias $-\gamma P(s_T)$ on the last step).
- 2026-11-30, `aim_p` owner (G1, phase 3): « AimPotentialShaping » — `get_metrics() const`, mirror of
  `PanoramaMaskLearner`, fed in `shape()` with the next potentials of live, uncut tanks.
- 2026-11-30, dead code (G2, phase 3): « Tout retirer » — probe `--aim_mask`, `view_sightings()` / `ViewSighting`
  and the `aim_mask_logits` fields of the network outputs leave with the labels.
- 2026-11-30, P8 (G2): « CSV + barre de progression » — metric `aim_p` = mean P(s) per decision, in `metrics.csv`
  and in the progress bar.

- 2026-11-30, P9 (G3, second phase) vision: « Remplacer par défaut » — `ConvolutionNetwork` 7 blocks flattened
  replaces `AimMaskNetwork` in the four agents, 557's defaults.
- 2026-11-30, P10 (G4, second phase): « Bat 557 à s14 et s21 » — reference 557 (game matches s11/s14/s21 exist);
  the potential helps if hit/shell and kills/tank exceed 557 beyond both sds on sides 1000 and 500 at s14 and s21,
  without more living tanks dry at 10 s / 30 s; otherwise the potential is removed. Stop at s21, ~8 h. No control run.
- 2026-11-30, P11 (G1, second phase): « Revenir à torch::Tensor » — `StateEncoding` leaves; verbatim:
  `torch::Tensor StateEncoder::forward(const torch::Tensor &vision, const torch::Tensor &panorama, const torch::Tensor &sensors)`,
  `torch::Tensor TwinQNetwork::encode(…)` (same parameters as now), `ActorRawOutput SacActor::act_from_encoding(const torch::Tensor &encoding)`.
- 2026-11-30, run 560: « L'arrêter maintenant » — the developer stops it; judged on s11 / s14.

## Open pieces

- P7 (G4, first phase, closed by P10) tactical training. Answer 2026-11-30 to « two runs test + control vs one test run »: « ouai on repart du
  cnn quatre block avec spatial softmax et si ca marche pas on testera avec le cnn sept block applati » — network of
  the test confirmed (4 blocks + spatial softmax, no supervision); fallback if it fails: the flattened 7-block CNN
  (a new G3 piece then). Not explicit: whether the control run (same tree, event reward, disposable worktree binary)
  is run beside the test — confirm before preparing it. Decision rule proposed: test better if at s14 and s21 the
  game match gives more kills per match and hit/shell than the control beyond noise, with E2 (shaped GAE) ≥ 0.05 at
  100-200 m; stop at s21.

## Steps

Steps 1-6 done 2026-11-30 (commit « feat(agent): shape the reward with a hit-probability potential, drop the aim-mask
supervision »): `core/shell_trajectory.*`, `core/aim_potential_shaping.*`, `TrainTankEnvironment::aim_potentials()`,
factories, `train.cpp`, `aim_p` metric, supervision removed in the four agents, probe column `aim_p`, docs and
decision rows. `final-check` green; E1 green (`tests_aim_potential_shaping.cpp`, `tests_shell_trajectory.cpp`).
Smoke (scratchpad, 3 episodes, ppo_liquid): no NaN, save loads in probe and match; `aim_potentials` 0.27 ms
(side 250) / 0.46 ms (side 1000) per decision for 32 tanks; probe `aim_p` side 250: mean 0.009, max 0.3,
15 % of decisions > 0.01. E2 on the smoke save_3 (one-step term only, near-random policy): corr(−Δbest_angle,
γP′−P) < 100 m 0.23 / 0.15, 100-200 m 0.10 / 0.16, 200-400 m 0.25 / 0.05, ≥ 400 m — / 0.07 (side 250 / 1000,
se 0.01-0.06).

Second phase:
7. Restore `networks/vision.{h,cpp}` from `25164f86`; switch the five owners and `sigma_gradients.cpp` to
   `ConvolutionNetwork`; delete `aim_mask.*` and `tests_aim_mask.cpp`; P11 as answered. Verify: build, tests.
8. Defaults: the four `*_hyperparams.h` back to 557's `vision_channels` / `group_norm_nums`. Verify: a fresh
   `config.json` diffs from 557's only by keys added since.
9. Docs: `docs/neural_architecture.md`, `docs/ARCHITECTURE.md` (class diagrams), `docs/USAGE.md` (defaults),
   `docs/decisions.md` row (spatial softmax without supervision removed, run 560 evidence).
10. `final-check`; smoke run in the scratchpad (3 episodes ppo_liquid: no NaN, save loads in probe and match);
    hand the developer the binary and command (G4: the developer launches).

## Evaluators

- E1 unit: on synthetic episodes, $\sum_t\gamma^t(r'_t-r_t) = -P(s_0)$ for a death and a truncation, and
  $\gamma^T P(s_T) - P(s_0)$ at the time limit; exact to 1e-5.
- E2 gesture credit: probe export on 557 s21 and 558 s14 actors is impossible (network changed) ⟹ on the smoke
  checkpoint and on the first saves of the run: corr of the corrective gesture with the one-step shaping term and
  with the shaped GAE, by range band. True: ≥ 0.05 at 100-200 m and ≥ event level below 100 m; false: ≤ 0.03 (event
  level, noise ±0.01).
- E3 landscape: `reward_landscape.py` on a probe export with the shaped reward: share of armed decisions on a flat
  return (≥ 100 m, ≥ 10° off) must fall below the event value of the same checkpoint.
- E4 game: `game-match` at s11, s14, s21 against the control run and 557 / 558 at equal saves (M7); decision rule
  written in the G4 question (P7).
- E5 (second phase) game: `game-match` s11, s14, s21 of the new run vs 557 s11/s14/s21, sides 1000 / 500, 8 matches,
  seeds 0-7; decision rule P10. CSV markers: D 700 before ~300 k (557: 281 k); hit at D 650 ≥ 0.2.

## Out of scope

- Out-of-field acquisition and approach (no potential term toward an enemy outside the field: measured null).
- Shell economy, empty-reserve rule, curriculum rule.
- Separate aim credit, per-group KL stop, any privileged critic input.
- The panorama encoder and its mask loss (kept).
