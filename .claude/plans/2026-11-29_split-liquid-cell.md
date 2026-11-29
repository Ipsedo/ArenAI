# Plan — split the ppo_liquid actor cell: drive cell and aim cell (S2)

## Status

`in progress`, 2026-11-29, every piece answered; code done 2026-11-29 (steps 1-6), tactical run pending. The developer: « J'aime bien S2 » then « Oui, plan S2 » (prepare the plan for a training they
launch themself). Not decided: nothing open.

## Why

Run 558 (`outputs/train_558_ppo_liquid`, aim-mask Feature `5f3a41fe`), knowledge
`.claude/knowledge/runs/2026-11-27-22-09-19_ElMatador_train_558_ppo_liquid/probes/trigger_collapse_cause.md`:

- Trigger collapse s14 → s21 (index 378 k → 567 k, D 850-900): probe side 1000, armed aligned (< 5°) $p_{fire}$
  0.146 / 0.094 / 0.073 / 0.012 / 0.052 at s14 / 15 / 16 / 17 / 21 (`probes/sigma/save_K.csv`); located in the liquid
  cell weights (cut 2, hybrid swaps).
- Throttle collapse (cut 8): `dir_y` μ ≈ 0, σ 0.094 → 0.025 (s11 → s17), entropy −0.98 → −2.27 below target −1
  although `alpha_dir_y` rises ×18; twin 557 σ_y 0.17-0.27, μ_y +0.17 → +0.40 (tanks drive).
- Drive PG through the cell (cuts 3b, 6, 7, `arenai_agent_trigger_gradients`): per-rollout RMS share vs fire PG
  ≈ 1.5-2× 557's at s14-s16, ×8 at s17, sign swinging — undecided (weak).
- Counterfactual replay s16 → s17 (cut 9, `arenai_agent_drive_cut_replay`,
  `outputs/train_558_ppo_liquid/probes/save_16_drive_cut_replay.json`): with the drive outputs' gradient kept out of
  the trunk, σ dir_y recovers 0.044 → 0.11-0.13 while the full copy collapses it to 0.020; the replay does not
  reproduce the trigger collapse (full copy's trigger rises), so its effect on the trigger is undecided.
- Refuted: range aliasing in the cell (cut 5, AUC 0.94), far-shot leak specific to 558 (cut 6, same in 557 s14),
  entropy as growing cause (cut 3), dense impact reward as remedy (cut 4).

Hypothesis under test: drive and aim/fire heads share one cell state $h$; the drive credit, amplified by
$\nabla_\mu\log\pi\propto 1/\sigma_y$, writes into the directions the trigger reads and the throttle collapses through the
trunk. Separating the cells removes the shared path.

Not the refused « separate aim credit » (decisions 2026-11-22 / 2026-11-24: aim advantage, split log-probs,
per-group KL stop): one advantage, one joint ratio, one KL stop, one optimizer are kept; only the network splits.

## Design

```mermaid
flowchart LR
  E["shared encoders<br/>aim-mask CNN → s, panorama p, sensors"] --> X["e_t = [s, p, sensors]"]
  X --> CA["aim cell (liquid)<br/>h_a"]
  X --> CD["drive cell (drive_liquid)<br/>h_d"]
  CA --> HA["mu/sigma canon, fire, zoom"]
  CD --> HD["mu/sigma dir_x, dir_y"]
  subgraph Legend
    L1["→ forward and gradient"]
  end
```

$$h_a^{t}=\mathrm{LTC}_a(h_a^{t-1},e_t),\qquad h_d^{t}=\mathrm{LTC}_d(h_d^{t-1},e_t)$$
$$\mu=[W^\mu_d h_d+b^\mu_d,\;W^\mu_a h_a+b^\mu_a],\quad \log\sigma=\mathrm{SoftClamp}([W^\sigma_d h_d,\;W^\sigma_a h_a]),\quad
p=\sigma(W^p h_a+b^p)$$

$e_t$: concatenated encoder output (3 spatial-softmax values, 64 panorama probabilities, 64 sensor features);
$W_d$ / $W_a$: rows of the continuous heads for drive (`dir_x`, `dir_y`) / aim
(`canon_x`, `canon_y`); $p$: fire and zoom probabilities. Loss, advantage, ratio, KL stop, α unchanged.

Shared surface: none of `LiquidActor`'s public signatures change (constructor, `act`, `act_sequence`,
`initial_state`); the recurrent state becomes $x=[x_a, x_d]$, `[B, 2·neuron_number]`, so `LiquidHiddenState`,
the rollout buffer and the trainer carry it unchanged; comments stating `[.., neuron_number]` for the actor
hidden become false and are fixed. `features` = $h_a$. Parameter names: aim cell keeps `liquid.*` (probes key on it),
drive cell `drive_liquid.*`; continuous heads `mu` / `sigma` (aim rows) and `drive_mu` / `drive_sigma` (P4). Old `actor.pt` (≤ 558) no longer loads.

## Validated pieces

Answers of 2026-11-29 (AskUserQuestion):
- P1 (G3) head assignment: drive cell → `dir_x`, `dir_y` (μ, σ); aim cell → `canon_x`, `canon_y` (μ, σ), fire, zoom.
  the developer: « Drive seul à part ».
- P2 (G3) the drive cell's gradient **flows** into the shared encoders (no stop-gradient). the developer: « Il remonte ».
  Note: the replay of cut 9 cut the drive gradient down to the encoders; S2 as validated separates only at the
  cell, so the replay's σ_y recovery is evidence for a stronger cut than the one trained.
- P3 (G3) cell sizes 128 + 128 (aim cell identical to 558's). the developer: « 128 + 128 ».
- P4 (G6) separate head modules: `drive_mu` / `drive_sigma` (Linear on $h_d$, 2 outputs, same SoftClamp + Exp) and
  `mu` / `sigma` (Linear on $h_a$, 2 canon outputs), concatenated in the order `dir_x, dir_y, canon_x, canon_y`.
  the developer: « Modules séparés ».
- P5 (G2) replace the single cell for every ppo_liquid run, no option; old `actor.pt` (≤ 558) no longer load.
  the developer: « Remplacer ».
- P6 (G4) tactical training protocol as written in Evaluators. the developer: « Oui, ce protocole ».

## Open pieces

(none)

## Steps

Steps 1-6 done 2026-11-29: two-cell `LiquidActor` (`drive_liquid.*`, `drive_mu`, `drive_sigma`; aim cell keeps
`liquid.*`, `mu`, `sigma`, `discrete`), `tests_liquid_actor.cpp` (zero cross-gradient both ways, both reach the
encoders, state 2·neuron_number, step = sequence), liquid tests moved to ≥ 3 continuous actions, `drive_cut_replay`
counts `drive_mu` / `drive_sigma` as heads, docs (`neural_architecture.md`, `USAGE.md`, `decisions.md`), `final-check`
green. Smoke (scratchpad, 3 episodes × 1 800 decisions, 32 tanks, same machine, back to back): no NaN, save loads in
`arenai_agent_probe` (`drive_sigma_*` columns present); 160 s per episode vs 137 s for the single-cell binary (+17 %).

7. G4 run (the developer launches): `train_559_ppo_liquid`, defaults (twin of 558 but for this Feature).
8. Evaluators below on its saves; record in the knowledge base; delete this plan with the last commit.

## Evaluators

Fast, before training (step 6): unit gradient-isolation test (known answer: zero cross-gradient); smoke speed.

Tactical training (P6, G4), twin of 558, one seed, the developer launches:
- Hypothesis: the shared cell carries the drive credit into the trigger and the throttle; split cells keep both.
- Variable: S2 only. Reference: 558 at equal index (curriculum is index-driven).
- Read at s17 (459 k) and s21 (567 k), probe side 1000 stochastic 4 episodes + `drive_sigma_*` columns:
  - confirmed: armed aligned $p_{fire}$ ≥ 0.07 at both (558: 0.012 / 0.052) and σ dir_y ≥ 0.1 (558: 0.026 / 0.028);
  - refuted: $p_{fire}$ ≤ 558's at s17 and s21;
  - partial: σ_y recovers but $p_{fire}$ collapses ⟹ throttle cause separated, trigger cause elsewhere;
  - then `game-match` s17 / s21 vs 558 s14 and 557 s14 (M7) before any « meilleur ».
- Stop: s21 (567 k ≈ 8-9 h at 558's pace × 1.17 measured smoke cost ≈ 10 h), or earlier on NaN / curriculum below 558 at equal index.

## Out of scope

The critic (single cell, unchanged); ppo / ppg / sac agents; the cause of the throttle collapse itself if S2 does not
remove it; restoring old checkpoints.
