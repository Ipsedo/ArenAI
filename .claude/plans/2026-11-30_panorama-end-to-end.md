# Panorama encoder trained end to end by the policy and the critic

## Status

`in progress` — 2026-11-30 (plan committed on the developer's « Commiter le plan »; phase 3
started 2026-11-30, pieces 8, 9, 11 answered the same day).

Decided by the developer (2026-11-30): the direction, verbatim « je veux que l'optimisation du
cnn panoramique soit intégré directement au gradient de la politique et de la critique », scope
« la résolution du panorama », « l'architecture du CNN », « comment on ramène ça en vecteur pour
la LTC ou le MLP (plus de aim mask ou autre) »; then pieces 1–7 below, one G3/G2 question each.

Not decided: the tactical training and its attribution (G4/G5, piece 10).

Sibling plan: `.claude/plans/2026-11-30_aim-potential-scale-free.md` (new aim potential). The
two are separate Features and separate runs.

## Why

Symptom (developer, game, run 561, 2026-11-30): « comment on optimise le cnn panoramique n'a pas
l'air de fonctionner : je me suis mis sur le flanc d'un ennemis et celui-ci n'a même pas tourné
la tourelle », « du coup il balaie toujours de la tourelle ».

Current state (`bff34760`, `docs/neural_architecture.md`): one `PanoramaMaskNetwork` per agent,
shared by actor and critic, 3 circular blocks stride 2 on 3 × 32 × 512, 1×1 → 4 channels, mean
over the 4 rows, 1×1 → 64 logits; trained only by `PanoramaMaskLearner` (BCE on simulator
labels); trunks read the 64 detached probabilities.

Measurements, bad news first:

- **Policy gradient alone taught the actor's panorama encoder nothing** — runs 554 / 555, s17, D
  950-1000 (`.claude/knowledge/runs/2026-11-25-21-06-10_ElMatador_train_554_ppo_liquid/run.md`,
  `…/2026-11-26-08-31-22_ElMatador_train_555_ppo_liquid/run.md`): encoder per network, 4
  channels × 64 columns flattened to 256, 512 × 32, old event reward. Actor encoder AUC
  0.52 / 0.54 / 0.56 / 0.57 at 0-60 / 60-100 / 100-200 / 200-400 m ≡ untrained 0.53 / 0.55 /
  0.55 / 0.55; critic encoder 0.80 / 0.67 / 0.58 / 0.56 (554, max over rows), 0.89 / 0.75 / 0.58
  (555, mean); off-field target side from the trunk at chance (0.48–0.58); credit of the event
  advantage on the off-field gesture |ρ| ≤ 0.015.
  **The design chosen here (pieces 2 and 5) is that montage** with four differences: 1024 × 64,
  one more block, a learned height fold instead of max / mean, and whatever reward the run uses.
- Mask-trained encoder (557 s14, `…557…/probes/seen_vs_stop.md`): detects (AUC 0.94 / 0.93 /
  0.85 / 0.78), decoded presence from its 64 probabilities 0.92 / 0.89 / 0.77 / 0.71, but the
  cell output loses it at range (0.61 / 0.45) and the turret treats a far on-axis target as no
  enemy. Perception worked; use did not.
- Resolution (same note, bench C): the 512 × 32 encoder is at its architecture's ceiling
  (0.935 / 0.926 / 0.861 / 0.757); far tanks are sub-pixel in height. At 0.4°/px a tank seen
  side-on is 13.5 × 7 / 6.7 × 3.5 / 3.4 × 1.8 px at 100 / 200 / 400 m (0.8°/px today: 6.7 × 3.5
  / 3.4 × 1.8 / 1.7 × 0.9).
- Height fold (decision 2026-11-26): supervised bench, every fold keeping the 64 columns reaches
  AUC 0.95 under 100 m; after 3 epochs max 0.69 vs mean 0.84. The learned fold has no
  measurement.
- Flank reaction on 561 is a game observation; no probe covers off-field reaction with the
  mask-trained encoder (557's probe stops at ±39.5°).

Not on disk any more: the labelled panoramas of 2026-11-25
(`outputs/comparisons/2026-11-25_exploration/panorama/`) that `bench_panorama_far.py` and the
bandit benches read. Any bench needs them regenerated, at the new resolution.

## Design

```mermaid
flowchart TB
    P["panorama uint8<br/>3 × 64 × 1024"] --> B1["Conv 3×3 s2, circular width · GroupNorm(2) · SiLU<br/>16 × 32 × 512"]
    B1 --> B2["Conv 3×3 s2, circular width · GroupNorm(4) · SiLU<br/>32 × 16 × 256"]
    B2 --> B3["Conv 3×3 s2, circular width · GroupNorm(8) · SiLU<br/>64 × 8 × 128"]
    B3 --> B4["Conv 3×3 s2, circular width · GroupNorm(8) · SiLU<br/>64 × 4 × 64"]
    B4 --> F["Height fold: Conv 4×1, no padding<br/>4 × 1 × 64"]
    F --> FL["Flatten<br/>256"]
    V["vision encoder<br/>256"] --> CAT["Concatenate<br/>z ∈ ℝ^576"]
    FL --> CAT
    S["state encoder<br/>64"] --> CAT
    CAT --> T["Trunk: LTC cell (128) or MLP 576 → 256 → 128"]
    T --> H["actor: μ, σ, p heads — critic: V(s)"]
    H -. "policy loss (actor instance)<br/>value loss (critic instance)" .-> B1

    classDef changed fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef kept fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    class P,B1,B2,B3,B4,F,FL,CAT,T changed
    class V,S,H kept
```

Legend: purple = changed (new size or new layer); grey = unchanged; solid arrows = data; dotted
arrow = the gradient of the owning network's loss, flowing back through every purple box, no
stop-gradient anywhere. One such encoder instance per network: the actor's receives the policy
gradient only, the critic's the value gradient only.

- Input scaling unchanged: $x \leftarrow 2x/255 - 1$. Padding by hand as today: circular in
  width, zeros in height.
- Channels `{3,16}, {16,32}, {32,64}, {64,64}`, groups `{2,4,8,8}`, fold output channels
  $C = 4$ (the existing `panorama_output_channels`).
- Fold: $y_{c,j} = \sum_{c'=1}^{64}\sum_{r=1}^{4} w_{c,c',r}\, h_{c',r,j} + b_c$, with $h$ the
  $64 \times 4 \times 64$ map after block 4, $r$ the row, $j \in \{0..63\}$ the bearing column
  (5.625° each), $c \in \{1..4\}$; then $y' = \mathrm{SiLU}(y)$ (piece 8).
- Output: $y'$ flattened, 256 values, column order kept; $z = [\text{vision } 256,\ \text{panorama }
  256,\ \text{state } 64] \in \mathbb{R}^{576}$; first trunk layer $128 \times 576$ (LTC $W_z$)
  or $576 \to 256$ (MLP).
- Ownership per agent, following the vision encoder exactly; each network builds its own
  `PanoramaEncoder` from `(panorama_channels, panorama_group_norm_nums,
  panorama_output_channels)` as it builds `ConvolutionNetwork`:
  - `ppo`, `ppo_liquid`: actor instance (policy loss), critic instance (value loss).
  - `ppg`: same; the actor instance also receives the auxiliary-phase loss.
  - `sac`: one instance in the online critic's state encoder (trained by $L_Q$), read detached
    by the actor; the target critic's `StateEncoder` builds its own copy, set by `hard_update`
    and moved by `soft_update` like the other encoders; the `requires_grad(true)` line goes.
- Wreck hatching (piece 9): `u_hatch.y` becomes the hatch period in pixels, 4 on every render
  target (`diffuse_fs.glsl`, `diffuse_shadow_fs.glsl`, `drawable_factory.cpp`, `diffuse.h`);
  the dFdy render-height computation goes. Vision identical pixel for pixel (128 / 32 = 4);
  panorama 2-px diagonal bands. `golden_hatched_64_64` regenerated by
  `./scripts/goldens_docker.sh --regenerate`.
- Constants: `PANORAMA_HEIGHT` 32 → 64, `PANORAMA_WIDTH` 512 → 1024
  (`arenai_core/include/arenai_core/types.h`); `PANORAMA_VIEWS` 4, `PANORAMA_VIEW_ASPECT` 4,
  vertical field ±14° unchanged. Each of the 4 views becomes 256 × 64.
- Cost, structural: 4× panorama pixels to render per tank per step (65 536 px, twice the main
  view's 32 768); rollout storage 300 steps × 32 tanks × 196 608 B = 1.9 GB (0.47 GB today);
  training and game throughput **not measured** (evaluator E2).

Removed (piece 6): `PanoramaMaskLearner` (`arenai_agent/src/agents/panorama_mask_learner.*`),
`panorama_mask_labels` (`arenai_agent/src/core/panorama_mask_labels.*`) and their tests, the
`observe` / `fit` / `save` / `get_metrics` calls (`train.cpp:110,122,197`, each trainer),
`AbstractTorchAgentFactory::get_panorama_mask_learner()`, hyperparameters and CLI options
`panorama_mask_learning_rate` / `_batch_size` / `_epochs` in the four agents,
`panorama_mask_optim.pt`, the `mask_loss` metric, the sigmoid 64-column output and its
`.detach()`, the shared-encoder subtraction in the trainers' `count_parameters`. Also removed
(developer, 2026-11-30, « Supprimer » and « pas d'exposition et on supprime sighting de la
sonde »): `TrainTankEnvironment::enemy_sightings()`, `EnemySighting` and its inline ray, the
probe's `--sightings` option and export. The parallel aim-potential branch extracts that ray
into a private `TrainTankEnvironment::in_sight(eye, target) const`: expect a trivial merge
conflict in `train_environment.{h,cpp}`, resolved at merge time, not here.

Shared surfaces touched (signatures fixed by piece 8):

```cpp
// networks/panorama_encoder.h, guard ARENAI_PANORAMA_ENCODER_H
// [B, 3, PANORAMA_HEIGHT, PANORAMA_WIDTH] uint8 -> [B, output_channels * PANORAMA_WIDTH / 16]
class PanoramaEncoder final : public torch::nn::Module {
public:
    PanoramaEncoder(const std::vector<std::tuple<int, int>> &channels,
                    const std::vector<int> &group_norm_nums, int output_channels);
    torch::Tensor forward(const torch::Tensor &panorama);
    int get_output_size() const;
private:
    torch::nn::ModuleList convolutions;
    torch::nn::ModuleList norms;
    torch::nn::Conv2d fold{nullptr};
    int output_size;
};
```

- `Actor`, `DistillationActor`, `ValueFunction`, `LiquidActor`, `LiquidCritic`: the parameter
  `const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder` becomes
  `const std::vector<std::tuple<int, int>> &panorama_channels, const std::vector<int>
  &panorama_group_norm_nums, const int &panorama_output_channels`; `StateEncoder` the same
  with `int panorama_output_channels`.
- The four trainers: `panorama_encoder` and `panorama_mask_learner` removed, the three panorama
  parameters added after `group_norm_nums`.
- The four factories: members `panorama_encoder`, `panorama_mask_learner` and the override
  `get_panorama_mask_learner()` removed; the pure virtual leaves `AbstractTorchAgentFactory`.
- `AgentFactory` (`agents/factory.cpp`) passes the three hyperparameters.

Consequences accepted by the answers: every existing checkpoint stops loading (network and
input size); the three game presets (`agent_presets.cpp`: ppo_liquid save_21, ppo save_3, ppg
save_38) stay listed and fail validation until new checkpoints exist (piece 11).

## Validated pieces

1. **Resolution** — 1024 × 64. Developer, 2026-11-30: « 1024 × 64 ». Set aside: 512 × 32,
   768 × 48.
2. **Ownership** — one encoder per network, as the vision encoder. Developer, 2026-11-30:
   « A · un encodeur par réseau ». Set aside: one instance shared by both losses.
3. **Blocks** — 4 circular blocks stride 2, channels 16, 32, 64, 64. Developer, 2026-11-30:
   « 4 blocs stride 2 ». Set aside: 3 blocks (128 columns), stride-1 block in front.
4. **Height fold** — learned convolution rows × 1. Developer, 2026-11-30: « Convolution apprise
   lignes × 1 ». Replaces the mean validated 2026-11-26 (`docs/decisions.md`).
5. **Vector** — flatten, $C = 4$, 256 values. Developer, 2026-11-30, after asking « ça fera
   combien de features si on flatten juste la sortie du cnn panoramique ? »: « Aplatir, C = 4 →
   256 ». Set aside: $C = 8$ (512), $C = 64$ (4 096), circular harmonics (56), attention.
6. **Mask supervision removed** — everything listed under « Removed » (`enemy_sightings` too,
   piece 8).
   Developer, 2026-11-30: « Tout retirer ».
7. **Shipped model** — work on `develop`. Developer, 2026-11-30: « Sur develop, preset
   retiré »; the « preset retiré » half is replaced by piece 11.
8. **Class design (G1)** — type `PanoramaEncoder` (developer, 2026-11-30: « PanoramaEncoder »);
   each network builds its own encoder from the three hyperparameters, trainers receive them,
   `get_panorama_mask_learner()` and the factory members removed (« Chaque réseau »); SiLU
   after the fold (« SiLU après le pli »); no exposure of the actor encoder's output, the
   probe's `--sightings` removed (« pas d'exposition et on supprime sighting de la sonde »);
   `enemy_sightings()` and `EnemySighting` deleted (« Supprimer »). Set aside: injection by the
   factory, linear fold, a `panorama_features` field in `LiquidActorOutput`.
9. **Wreck hatching (G3)** — fixed 4-px period on every render. Developer, 2026-11-30:
   « Période fixe 4 px ». Set aside: keep height / 32 (1-px checkerboard on 64 px), uniform
   dark on the panorama.
11. **Shipped files and presets (G2)** — `agent_presets.cpp` and `resources/trained_models/`
    left untouched. Developer, 2026-11-30: « tu les laisses pour l'instant ». The three presets
    fail to load until new checkpoints exist.

## Open pieces

10. **Tactical training (G4) and attribution (G5)** — asked once the binary exists; the
    developer launches it. The run differs from any reference by a package (resolution, blocks,
    fold, flatten width, ownership, no mask loss): the effect of one piece cannot be attributed,
    only the package's. With the new potential in the same run, potential and panorama cannot be
    separated either: isolating order = run P (561's code + new potential, reference 561), then
    run Q (P + this plan, reference P). Both at once ⟹ G5: only on the developer's typed
    imposition. Decision rule to propose on game matches (sides 1000 / 500, 8 matches, seeds
    0-7): the developer's criteria « trouve les ennemis », turret reaction to an off-field
    enemy, kills/tank and hit/shell beyond both sds, no more living tanks dry at 10 s / 30 s.

## Steps

1. Done 2026-11-30: code facts verified.
2. Done 2026-11-30: pieces 8, 9, 11 answered and recorded.
3. `arenai_core/include/arenai_core/types.h`: panorama constants. Check every size derived from
   them (`thread_pool.cpp`, renderer targets, tests). Golden images of `arenai_core` /
   `arenai_view` touching the panorama: `./scripts/goldens_docker.sh --regenerate` (intended
   render change), never the regeneration switch to turn CI green. Hatching per piece 9.
4. `PanoramaEncoder` per piece 8 in `arenai_agent/src/networks/panorama_encoder.{h,cpp}`
   (replaces `panorama_mask.*`): 4 blocks, fold, SiLU, flatten; its unit tests (E1).
5. Networks and state encoder own their instance; factories and `AgentFactory` build it from
   the hyperparameters; defaults `panorama_channels` 4 pairs, `panorama_group_norm_nums`
   `{2,4,8,8}`, `panorama_output_channels` 4 in the four `*_hyperparams.h`.
6. Remove the mask supervision (piece 6) in trainers, factories, `train.cpp` (:110, :122,
   :197), hyperparameters, tests; remove `enemy_sightings()` / `EnemySighting`; remove the
   probe's `--sightings`; adapt the four probe sources building the encoder or the learner:
   `probe/probe.cpp`, `probe/trigger_gradients.cpp`, `probe/drive_cut_replay.cpp`,
   `probe/sigma_gradients.cpp`.
7. SAC: target critic owns and Polyak-moves its panorama encoder copy.
8. Dropped (piece 11): desktop presets and shipped files untouched.
9. Docs, same commit as the code they describe: `docs/neural_architecture.md` (inputs, actor /
   critic diagrams, panorama section, SAC table), `docs/ARCHITECTURE.md` (lines 444, 513,
   653-741: sizes, `PanoramaMaskLearner` class and sequence), `docs/USAGE.md` (panorama options
   and defaults, mask options and `--sightings` removed), `README.md` if it states a size, `docs/decisions.md`
   (rows: end-to-end panorama with pieces 1–7, mask loss removed, mean fold replaced).
10. Skill `final-check`.
11. Evaluator E2; piece 10 (G4/G5); hand the binary and the command
    to the developer.

## Evaluators

- **E1 — unit tests** (seconds). `[B, 3, 64, 1024]` uint8 → `[B, 256]`; rolling the input by 16
  px in width rolls the pre-flatten ring by one column (circular padding holds through 4
  blocks); after one actor update and one critic update of each agent, the two encoder
  instances hold different weights and both moved; no parameter named after the mask remains;
  save then load restores identical outputs.
- **E2 — smoke run, cost of 1024 × 64** (a few minutes, scratchpad, never `outputs/`). No NaN,
  saves load, probe and match binaries read them; steps/h against 561's ≈ 50 k/h on the same
  machine. Reported to the developer as the measured cost before piece 10.
- **E3 — does the actor's encoder learn**: not measurable after this plan (developer's choice,
  2026-11-30: « pas d'exposition et on supprime sighting de la sonde »): no source exposes the
  actor encoder's output and the `--sightings` export is gone. Only the game judges (piece 10).
- **Pre-run bench, optional (M2)** — bandit bench with this exact encoder learned from scratch
  by a noised policy gradient (ρ 0.05 / 0.02), off-field target side accuracy; previous result
  for a from-scratch encoder: 0.50–0.53. Needs the labelled panoramas regenerated at 1024 × 64
  (probe export on a binary built with the new constants). Run only if the developer lifts
  « pas de sonde ou autre test/bench pour l'instant » (2026-11-30).
- **Game** — only a training decides (M7): piece 10.

## Out of scope

- The aim potential (sibling plan).
- The main-view encoder, the trunk, the heads, the reward.
- Circular harmonics, attention, a shared encoder: set aside by the answers, not built as options.
- Any auxiliary or supervised loss on the panorama.
