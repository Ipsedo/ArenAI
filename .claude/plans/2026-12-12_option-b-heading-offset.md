# Plan — option B: a canon heading offset action

## Status

`in progress`, 2026-12-12.

- Decided by the developer (2026-12-12): the principle, « ok pose-moi les questions pour coder B », after the
  illustration of B ($\psi \leftarrow \psi + 180\,o + 18\,r^3$) and its network diagram. Validates the principle only.
- Not decided: every piece below.

## Why

Run 571 (`ppo_liquid`, `b38d906d`), knowledge note
`.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/matches/save_48_dump_root_cause.md`:

- P1 symptom: the gun does not turn toward an enemy outside the zoomed field (± 22.5°); 58 % of nearest enemies
  < 150 m are beyond 40° (M41).
- Credit exists but is ≈ 1–2 % of an ideal step (M46, M50): the head's push toward the off-field side is
  $\rho \approx 0.01$–$0.02$ times an oracle's; per-decision yaw noise (1–1.6° per σ) is undone within 1–3 s (M25),
  so the aim potential, which only pays lasting changes of $\phi$, telescopes to ≈ 0 (M51 discussion).
- Discarded levers (M6): whitened head step (M49), aim shaping divided by its sd ≡ $c$ 140 (M51), longer horizon
  (M25), bearing-shared readout (refused as a patch, M40).
- B passes its removal test on the credit (M52, scratch `b_with_potential.py` on the M33 / M42 probe exports, s48,
  side 500): per jump, trainer credit $\mathrm{gae}_t + (\gamma\phi(s_{end}) - \phi(s_t))/\sigma_R$ on the signed
  jump: +3.6 se at Gaussian sd 60° every 30 decisions (proposed), +5.5 / +9.7 se at the exact bearing (limit);
  per-sample correlation ≈ 0.06 vs ≤ 0.02 for a per-decision gesture. Scope: imposed held turns, policy not retrained.

## Design

Symbols: $\psi$ world yaw set point of the canon (`GunLaying::yaw`); $r \in [-1, 1]$ the current canon-yaw action
(`canon_x`, joystick $r^3$, 18° per decision at full scale: `ENEMY_TURRET_RADIAL_VELOCITY` = π rad/s, 3 frames of
1/30 s); $o = \tanh(u_o)$, $u_o \sim \mathcal N(\mu_o, \sigma_o)$ the new action; per decision
$\psi \leftarrow \psi + 180°\,o + 18°\,r^3$. Realised agent-side (B5): the jump is a carried lead executed at the turret's maximum rate.

```mermaid
flowchart LR
    H["trunk output h ∈ R^128"] --> MU["μ, σ ∈ R^4 (dir_x, dir_y, canon_x r, canon_y)"]
    H --> MO["μ_o, σ_o (new, Linear 128→1 each)"]
    H --> P["p ∈ [0,1]^2 (fire, zoom)"]
    MO --> O["o = tanh(u_o)"]
    MU --> R["r³ (aim response)"]
    O --> SP["HeadingLead (agent): lead += 180°·o, joystick x = clamp(r³ + lead/18°)"]
    R --> SP
    SP --> T["user_input right joystick x → turret (unchanged, ≤ 18° per decision)"]
    classDef new fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class MO,O,SP new
```

Legend: green = new or changed; grey = unchanged.

Code facts (tree at `1eef07d6`, re-verified at `4d0f3603`; no tank respawns mid-episode):
- `controller::user_input` (`arenai_controller/include/arenai_controller/inputs.h`) carries two joysticks and two
  buttons, shared by the player's gamepad and the agents (`TorchAction::to_actions`, `arenai_agent/src/agents/torch_types.cpp`).
- `TurretItem::apply_input` calls `GunLaying::rotate_turret(-x · max_rad_per_frame)` every physics frame;
  `TurretItem::lay` moves the hinge ≤ `max_rad_per_frame` toward `turret_angle` and, when the target is not reached,
  **anchors the set point back to the reached angle** (`anchor_turret`) — today a set point never leads the turret.
- `model::ENEMY_NB_CONTINUOUS_ACTION = 2 + 2` (`arenai_model/include/arenai_model/constants.h`) sizes every agent's
  continuous head (ppo, ppo_liquid, ppg, sac) and every probe; checkpoints with 4 outputs do not load with 5.
- `continuous_target_entropy` (4 values) and `initial_sigma` (0.3 ⟹ sd ≈ 50° of $180\,o$) per agent hyperparams.

## Validated pieces

- Principle of B (2026-12-12, see Status).
- **B1 — when $o$ acts**: every decision (2026-12-12, « À chaque décision »; options put: every K = 30 decisions as
  measured in M52 / every decision). Risk recorded: M52 measured sparse jumps; with $\sigma$ 0.3 the set point jumps
  ≈ 50° per decision at init — E2 measures B's credit under this exploration before any training.
- **B2 — set point leading the turret**: held (2026-12-12, « Consigne tenue »): the set point may lead the turret,
  the hinge slews at its maximum rate; anchoring no longer cancels the jump part.
- **B3 — scope**: all agents (2026-12-12, « Tous les agents »): `ENEMY_NB_CONTINUOUS_ACTION` 4 → 5; current
  checkpoints and the desktop preset (572 s15) become unloadable until a new run.
- **B4 — initial exploration**: the common `initial_sigma` 0.3 and entropy target −1 (2026-12-12, « σ commun 0,3 »).
- **B5 — input path**: agent-side actuator (2026-12-12, « Actionneur côté agent »; the developer first asked « c'est
  propre à l'agent ça peut pas être encapsulé quelque part sans leak pour le joueur et/ou les tanks en général ? »).
  For enemies the turret's maximum slew (π rad/s, 18° per decision) equals the joystick's full scale, so the jump is
  executed agent-side as a carried lead turned into the canon-yaw rate; `user_input`, `GunLaying`, `TurretItem`, the
  player untouched. B2 « consigne tenue » is realised by the lead. The earlier answer « dans GunLaying » (B5b) is
  superseded: no model change. Validated declaration:
  ```cpp
  // arenai_agent/src/agents/heading_lead.h
  // per tank, the turret heading jump not yet commanded (rad)
  class HeadingLead {
  public:
      explicit HeadingLead(int nb_tanks);
      // network actions -> joysticks, the canon yaw rate carrying the pending jump
      std::vector<core::Action> actuate(const TorchAction &action);
      void reset(int tank);

  private:
      std::vector<float> leads;
  };
  ```
  Per tank and decision, with $q = 18°$ the full-scale rate per decision and $\ell$ the lead (deg):
  $\ell \leftarrow \mathrm{wrap}(\ell + 180\,o)$ (B9); $j = \mathrm{clamp}(r^3 + \ell/q, -1, 1)$ (joystick x); $\ell \leftarrow \ell - q\,(j - r^3)$.

- **B7 — `TorchAction::to_actions()`**: removed (2026-12-12, « Supprimer »); its body (joysticks, $r^3$, buttons)
  moves into `HeadingLead::actuate`; its tests become `actuate` tests with $o = 0$.
- **B8 — lead of the game path** (G1, phase 3): game decorator (2026-12-12, « Décorateur jeu »; supersedes the
  first answer « Membre privé de l'agent », re-opened because $q = \pi\ \mathrm{rad/s} \times$ `wanted_frequency`
  $\times$ `action_repeat` is run config). `HeadingLead(int nb_tanks, float decision_seconds)`,
  $q =$ `ENEMY_TURRET_RADIAL_VELOCITY` $\times$ `decision_seconds`. New private
  `arenai_agent/src/agents/heading_lead_agent.h`:
  ```cpp
  class HeadingLeadAgent final : public AbstractAgent {
  public:
      HeadingLeadAgent(std::shared_ptr<AbstractTorchAgent> agent, float decision_seconds);
      std::vector<core::Action> act(const std::vector<core::State> &states) override;
      void load(const std::filesystem::path &agent_folder) override;
  private:
      std::shared_ptr<AbstractTorchAgent> agent;
      float decision_seconds;
      std::optional<HeadingLead> lead; // emplaced with states.size() at the first act
  };
  ```
  built by `AgentFactory`; `load` moves into `AbstractTorchAgent`; the four agents drop `AbstractAgent` and their
  `act(states)`. Public `agent.h` / `factory.h` unchanged. A fresh agent per match / game session resets the lead.
- **B9 — lead wrap**: $\ell \leftarrow \mathrm{wrap}_{(-180°, 180°]}(\ell + 180\,o)$ every decision
  (2026-12-12, « Oui, modulo 360° »): $\psi$ is an angle, the turret takes the short way.

## Open pieces

- **B6 — tactical training** (G4): hypothesis, reference run 571, decision rule — after the code.

## Steps

1. Failing tests first (`arenai_agent/tests`): `HeadingLead` with $o = 0$ gives joysticks bit-identical to today's
   `to_actions()`; a 90° jump gives 5 decisions at full rate then the rate of $r$ alone; a jump against a saturated
   $r$ is carried, not lost; `reset` clears the lead.
2. `arenai_agent/src/agents/heading_lead.{h,cpp}` (B5 with B8's constructor) and `heading_lead_agent.{h,cpp}` (B8).
3. `ENEMY_NB_CONTINUOUS_ACTION` 2 + 2 → 2 + 2 + 1 (B3); per agent hyperparams (ppo, ppo_liquid, ppg, sac)
   `continuous_target_entropy` gets a fifth −1 (B4); every slice of the continuous action (probes: drive 0–2,
   canon_x 2, canon_y 3; SAC critic input 576 + 4 → 576 + 5) re-read for index 4 = $o$.
4. Every `to_actions()` caller (`train.cpp`, the four agents' `act(states)`, probes `probe.cpp`,
   `panorama_gradients.cpp`, `trigger_gradients.cpp`, `sigma_gradients.cpp`, `drive_cut_replay.cpp`) goes through one
   `HeadingLead` owned by the driver of the episode (constructor injection where a class drives it); `reset` at every
   environment reset; whether a dead tank ever respawns mid-episode verified in the code (if it does, reset there).
5. Probe exports: `mu_canon_o`, `sigma_canon_o`, `act_canon_o`, `lead` columns; the oracle writes $o = 0$.
6. Docs in the same commit: `docs/neural_architecture.md` (heads $\mu, \sigma \in \mathbb R^5$, $o$ and the lead),
   `docs/ARCHITECTURE.md` (the actuator in the agent flow), `docs/USAGE.md` (probe columns), `docs/decisions.md`
   (B adopted; checkpoints before it unloadable, the desktop preset waits for a new run), knowledge `INDEX.md`.
7. Skill `final-check`; `.venv/bin/python -m pytest -q .claude/skills` if a skill script changes.
8. Evaluators below.

## Evaluators

Written before the code (M1):
- **E1 unit**: the tests of step 1 pass.
- **E2 credit at init** (launch ⟹ G7, budget announced with its stopping point): a disposable smoke run's `save_0`
  with the new head (scratchpad), sampled probe at side 300, 32 episodes; slope of the trainer's advantage plus the
  aim potential (`b_with_potential.py` form) on $180\,o$ signed toward the off-field nearest > 2 se ⟹ B carries credit
  under its own exploration (every decision, B1); ≤ 2 se ⟹ report before any G4 question (B1's risk realised).
- **E3 game** (M7): only the game judges a trained run; G4 rule in B6.

## Out of scope

- Pitch (`canon_y`) offset; fire / trigger waste (P3); the shell dump (P4).
