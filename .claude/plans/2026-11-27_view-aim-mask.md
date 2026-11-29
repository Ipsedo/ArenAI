# Plan — supervised aim mask on the main view, read by a spatial softmax

## Status

`in progress`, 2026-11-27 (validated and committed; execution started 2026-11-27, open G1/G2 pieces answered). The developer: « Oui, plan A » (direction: supervised presence map of the main view, added as
an input next to the CNN); bench requested by the developer: « CNN 4 blocks qui va en aim mask (pour le supervised) et en
spatial softmax vers les actions (pour le RL) »; injection chosen: « Softmax du logit masque ».
Not decided: the pieces listed under **Open pieces**.

## Why

Run 557 (`617269ca`), save_14 ≈ 378 k, D 850. The developer in game: « tourne de la tourelle le canon bas et ne vise que de
près des fois ». Knowledge: `.claude/knowledge/runs/2026-11-27-13-44-18_ElMatador_train_557_ppo_liquid/probes/save_14.md`,
`probes/seen_vs_stop.md`, `matches/save_14.md`.

- Probe (train rules, side 550/1000): at 100-200 m 85 % of shots off-axis in yaw (hit 0.01-0.03); aligned far shots hit
  0.27-0.35 ⟹ not a reward-economy cause. Elevation error +4 to +7° beyond 100 m, 0-2° under 100 m. Elevation oracle
  alone +9 % / +31 % hits/tank-s.
- Seen-vs-stop (`.claude/skills/rl-hypothesis/scripts/seen_vs_stop.py`, probe `--features --sightings`, side 1000,
  s14 vs s0): visible target at 100-200 / 200-400 m decodes from the panorama probabilities 0.77 / 0.71, from the main
  CNN 0.52 / 0.43 (chance), from the cell 0.61 / 0.45; turret stop with the target on the axis 0.10 / 0.02 = no-enemy
  level (0.03). The main CNN, trained by policy gradient only, is blind beyond 100 m; far elevation is unlearnable
  without it (the panorama averages its rows).
- Bench C (`bench_panorama_far.py`): panorama encoder already at its resolution ceiling (+0.05 / +0.07 at best). Set aside.
- Bench A / A' (`bench_view_map_injection.py`, `bench_view_spatial_softmax.py`; 551 s20 forced-zoom frames, map
  blocks 1-4 + 1×1 trained on footprint labels on 2026-11-23): side of the nearest visible enemy learned by REINFORCE
  at advantage SNR ρ 0.02, 100-200 / 200-400 m: spatial softmax of the mask logit 0.85-0.87 / 0.79-0.80; flat mask
  0.67-0.70 / 0.62-0.65; 557's PG CNN 0.57-0.59 / 0.51-0.53. PG-learned spatial channels add nothing.
- Bench A'' (`bench_view_mixed.py`, the chosen mixed trunk, one seed): mask coefficient 1 ⟹ mask AUC 0.99 / 0.98 at
  100-200 / 200-400 m and softmax head 0.87 / 0.80 at ρ 0.02, identical to mask-only blocks; the flat PG path gains
  0.84 / 0.75 vs 0.55 / 0.53 with PG alone. Coefficient 0.1: 0.79 / 0.71 softmax head, 0.77 / 0.66 flat.
- Prior knowledge: presence head on the PG CNNs (552, `db9a825a`) removed 2026-11-25 (no game gain, canon held low
  −14 to −21°); spatial softmax on the PG CNN + spatial aim action (553) removed 2026-11-25. This plan differs from
  both: a 4-block vision CNN with no flat output, supervised by the mask, the RL reading only the 3 spatial-softmax
  numbers of the mask logit (benches A', A''' are the new evidence; RL alone on a spatial softmax fails at range, 553).

## Design

```mermaid
flowchart LR
    V[vision 3×128×256] --> C[vision CNN, 4 blocks]
    C -->|8×16×128| M[1×1 mask head]
    M -->|logits ℓ 8×16| L[mask BCE ×1 in the PPO loss]
    M -->|ℓ| S[spatial softmax: x̄, ȳ, tanh max ℓ/4]
    S --> T
    P[panorama mask p 64, detached] --> T
    Z[sensors] --> T
    T --> H[μ, σ, fire]
```

Legend: solid arrows = forward and backward (the policy / value gradient flows back through the spatial softmax). The vision reaches the trunk only through $s$: blocks 5-7 and the flattened CNN output are removed
(developer, 2026-11-27: « on avait dit pas de Blocs 5-7, à plat »).

Mask head: a 1×1 convolution on the output (8×16×128) of each 4-block vision CNN, actor and critic: logits $\ell_{rc}$,
$r \in \{0..7\}$, $c \in \{0..15\}$. Actor loss $\mathcal{L}_\pi + 1\cdot\mathcal{L}_{aim}$, critic loss
$\mathcal{L}_V + 1\cdot\mathcal{L}_{aim}$ (each with its own head).

$$\mathcal{L}_{aim}=\frac{1}{\sum_{rc} m_{rc}}\sum_{r,c} m_{rc}\,\mathrm{BCE}(\ell_{rc}, y_{rc})$$

- $y_{rc}=1$ when cell $(r,c)$ intersects the projected footprint (half-length 3.5 m, half-height 1.5 m, as bench
  `banc_carte.py`) of an enemy in sight; $m_{rc}=0$ on cells covered only by an enemy out of sight, else 1 (as the
  panorama mask). The policy loss $\mathcal{L}_\pi$ / value loss $\mathcal{L}_V$ are the agent's existing losses.

Spatial softmax read by the trunks, with $x_c, y_r \in [-1, 1]$ the cell centres:

$$\pi_{rc}=\frac{e^{\ell_{rc}}}{\sum_{r'c'} e^{\ell_{r'c'}}},\quad
s=\Big(\sum_{rc}\pi_{rc}\,x_c,\ \sum_{rc}\pi_{rc}\,y_r,\ \tanh\big(\tfrac{1}{4}\max_{rc}\ell_{rc}\big)\Big)\in[-1,1]^3$$

The liquid cell input (and each other agent's trunk input) grows by 3; the critic reads its own $s$.

## Validated pieces

- Direction A (2026-11-27, « Oui, plan A »).
- Trunk reads the spatial softmax of the mask logit, 3 values (2026-11-27, « Softmax du logit masque »).
- Gradient (2026-11-27, « Gradient RL aussi »): $s$ is not detached; the policy / value gradient flows through the
  spatial softmax into the mask logits and blocks 1-4, beside the mask BCE. Bench A''': equal to detached, mask intact.
- Panorama lever C set aside (bench C: encoder at its resolution ceiling).
- Encoder (2026-11-27, « Blocs 1-4 du CNN PPO », corrected « on avait dit pas de Blocs 5-7, à plat »): the agent's
  vision CNN is cut to its first 4 blocks; the mask head sits on block 4; no flattened output, no blocks 5-7: the trunk
  reads the vision only through $s$. Evidence: bench A' and the « mask only » row of A'' (softmax head 0.86 / 0.81 at
  100-200 / 200-400 m, ρ 0.02; 0.81 under 60 m, ≈ 557's PG CNN 0.79-0.80 at ρ 0.05).
- Third value of $s$ (2026-11-27, « Borné tanh(·/4) »): $s_3=\tanh(\max_{rc}\ell_{rc}/4)$; bench A''' ρ 0.02:
  0.87 / 0.83 vs 0.71 / 0.72 raw.
- Label: projected footprint of each enemy in sight (2026-11-27, « Empreinte »).
- Critic (2026-11-27, « Sa propre tête masque »): a mask head on block 4 of the critic's PG CNN too, its own mask
  loss; the critic's cell reads the spatial softmax of its own head.
- Optimisation (2026-11-27, « Dans la loss PPO, coef 1 »): the mask BCE is added with coefficient 1 to the actor loss
  (and the critic's mask BCE to the critic loss), same optimisers; labels are stored with each transition in the
  rollout / replay buffer.
- Metric (2026-11-27, « Oui, CSV seulement »): `aim_mask_loss` for actor and critic, CSV only (`get_csv_only_metrics`).
- Scope: all four agents, ppo, ppo_liquid, ppg, sac (2026-11-27, « Quatre agents »).
- Projection source (G1, 2026-11-27, « VP du rendu »): the exact view-projection of the rendered vision frame.
  `view::AbstractRenderer` gains `virtual glm::mat4 last_view_projection() const = 0;` (moved up from
  `AbstractPlayerRenderer`); `EnemyVisionThreadPool::read_view_projection(int index) const` (a
  `utils::DoubleBuffer<glm::mat4>` per tank written with the vision frame); protected
  `std::vector<glm::mat4> BaseTanksEnvironment::read_view_projections() const`;
  `struct ViewSighting { float left, right, bottom, top; bool in_sight; }` (NDC footprint) and
  `std::vector<std::optional<std::vector<ViewSighting>>> TrainTankEnvironment::view_sightings()`.
- Label storage (G1, 2026-11-27, « on_aim_mask »): `struct AimMaskLabels { torch::Tensor labels; torch::Tensor weights; }`
  ([N, rows, columns]) and pure `AimMaskLabels aim_mask_labels(const std::vector<std::optional<std::vector<ViewSighting>>> &,
  int rows, int columns)` (dead tank: zero weights) in `core/aim_mask_labels.h`;
  `virtual void AbstractStepCollector::on_aim_mask(const AimMaskLabels &labels) = 0;` called by `train.cpp` before
  `act`; `aim_mask_labels` / `aim_mask_weights` tensors in each `*InputStep` / `*Rollout` / SAC replay batch.
- Network (G1, 2026-11-27, « AimMaskNetwork »): `networks/aim_mask.h`, `struct AimMaskOutput { torch::Tensor logits; /* [B, rows, columns] */
  torch::Tensor spatial; /* [B, 3] */ }`, `class AimMaskNetwork { AimMaskNetwork(channels, group_norm_nums);
  AimMaskOutput forward(const torch::Tensor &vision); }`, free `std::tuple<int, int> aim_mask_grid(int nb_blocks)`;
  replaces `ConvolutionNetwork` (deleted); actor / critic output structs gain `aim_mask_logits`.
- Loss (G1, 2026-11-27, « Fonction pure »): `torch::Tensor aim_mask_loss(const torch::Tensor &logits, const torch::Tensor &labels,
  const torch::Tensor &weights)` in `networks/aim_mask.h`, $\sum w\,\mathrm{BCE}/\sum w$; callers pass weights × their validity mask.
- Size (G1, 2026-11-27, « get_output_size() »): `int AimMaskNetwork::get_output_size() const` (3).
- Outputs (G1, 2026-11-27, « Structs de sortie »): `struct ValueOutput { value; aim_mask_logits; }` returned by
  `ValueFunction::value` and `DistillationActor::value`; `struct StateEncoding { encoding; aim_mask_logits; }` returned by
  `StateEncoder::forward` and `TwinQNetwork::encode`; `ActorRawOutput` gains `aim_mask_logits`.
- SAC / PPG (2026-11-27, « Partout où le CNN apprend »): SAC one mask head on the shared `StateEncoder`, BCE ×1 in the
  critic loss; PPG BCE in the policy, value and auxiliary losses.
- Coefficient (G2, 2026-11-27, « Constante 1 »): `constexpr float AIM_MASK_COEFFICIENT = 1.f;` in `networks/constants.h`.

## Open pieces

- Evidence for the gradient piece (bench A''', `probes/seen_vs_stop.md`): detached and RL-through-$s$ equal (0.87 / 0.83
  vs 0.89 / 0.82 at 100-200 / 200-400 m, ρ 0.02, max logit bounded), mask unchanged; bounding the max logit
  ($\tanh(\max\ell/4)$) removes a ρ 0.02 drop; 1 of 2 seeds locks its jointly trained head on the inverted sign.
- G4 run: twin of 557 differing by this Feature only; hypothesis, decision rule, stopping point, cost; the developer launches.

## Steps

Steps 1-6 done 2026-11-27 (code, tests, docs, `final-check` green; smoke run: no NaN, `aim_mask_loss_*`
in the CSV, labels drawn on frames land on the visible enemies, save loads in the probe). Probe export
`--aim_mask` + `.claude/skills/rl-hypothesis/scripts/aim_mask_auc.py` give the stage-1 evaluator.

7. G4 run (the developer launches): `train_558_ppo_liquid`, defaults (twin of 557 but for this Feature).
8. Evaluators below on its saves; record in the knowledge base; delete this plan with the last commit.

## Evaluators

Written before the code (M1):
- On the run: `aim_mask_loss` decreasing; probe stage 1 for the aim mask: AUC per distance of the target cell
  vs empty cells ≥ 0.85 at 100-200 m by the first save where D ≥ 700 (bench: 0.96 at 1 % FP).
- Integration (`seen_vs_stop.py` stage 2, adapted to the new features): visible target 100-200 m decodable from the cell
  ≥ 0.75 (557 s14: 0.61).
- Loss of non-enemy vision: game match counts of deaths by arena exit / stuck on obstacles not above 557.
- Decision (stage 3): turret stop with an on-axis target at 100-200 m ≥ 0.30 (557 s14: 0.10); aligned share of
  100-200 m shots ≥ 0.30 (557 s14: 0.13-0.15).
- Game (`game-match`, sides 1000/500, 8 matches, vs 557 at equal index): tanks without a hit at side 1000 below
  557's beyond sd; armed gun < −5° not above 557 (552 guard); dry at 10/30 s not worse.
- Refuted if stage 3 stays ≤ 0.15 at 100-200 m while stage 1 ≥ 0.85: the cell does not use $s$ (same failure as the
  panorama), the lever is the credit, not the input.

## Out of scope

Reward changes (Φ refused 2026-11-22/24), the panorama encoder (C), turret action space (pointer, B), elevation
assistance, wreck handling.
