# Plan — cubic response of the turret heading jump (option B)

## Status

`validated`, 2026-12-12.

- Decided by the developer (2026-12-12): « on conçoit l'extension de B pour garder la cible »; then, on the risk below,
  « Saut cubique 180°·o³ » (options put: cubic jump / keep B linear / measure first).
- Not decided: the tactical training (B6 protocol to restate, G4).
- No extension of B that *improves* holding passes a removal test (see Why): this plan only stops B from *destroying*
  holding during training.

## Why

Option B (`208829f2`, `docs/decisions.md` 2026-12-12 row « turret heading jump `canon_o` »): per decision
$\psi \leftarrow \psi + 180°\,o + 18°\,r^3$, $o = \tanh(u)$, $u \sim \mathcal N(\mu_o, \sigma_o)$, sampled in training.

- Risk: the jump's exploration noise is $180°\,\sigma_o$ per decision near a target: 54° at init ($\sigma_o$ 0.3), 9–16° at
  $\sigma_o$ 0.05–0.09 (entropy target −1 ⟹ $\sigma \approx 0.09$). Reference (`docs/decisions.md` 2026-12-08, cubic aim
  response): an oracle with σ 0.05 noise on a *linear* 18° command (0.9° per decision) holds within 1° on 0.39 of the
  time vs 0.76–0.83 through a cubic one. B's noise is 10–18× that.
- Measured (M59, 571 save_48, side 500, imposed linear jump noise carried as B's lead): time within 2° of a target
  < 150 m 0.28 → 0.10 at 9° and 0.07 at 16° per decision; hits per tank −3.6 / −6.1 (−43 % / −76 %).
- Holding is worth +3.5 hits per tank (fine-only oracle, M56 of
  `.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/matches/save_48_dump_root_cause.md`,
  571 save_48, side 500); time within 2° of a target < 150 m 0.28 (policy) vs 0.46 (fine-only oracle) vs 0.62 (laid, M27).
- Extensions of B to *improve* holding, set aside: a linear fine offset (run 570, linear command: same 1.6° error,
  fine-correction credit within ± 2 se, `save_36_far_cause.md` §12); a lock-on actuator = assisted aim in the game,
  refused 2026-11-16. The bound on holding is the reading of the fine error (1.6–1.8°, M28), not the action.
- Refuted the same day as the rest of the laid gain: in-view acquisition speed (M57b), target choice (M58).

## Design

$$\psi_{t+1} = \psi_t + 180^\circ\, o_t^3 + 18^\circ\, r_t^3$$

Near a target ($\mu_o \approx 0$) the jump noise is $\approx 180°\cdot 3\mu_o^2\sigma_o + 180°\,\sigma_o^3$ → 0.48° sd at
$\sigma_o$ 0.09 (linear: 16.1°); $|o| \to 1$ still jumps 180°. $\log\pi$, entropy and losses stay on $o$ (as for $r$).

```mermaid
flowchart LR
    H["trunk output h ∈ R^128"] --> MO["μ_o, σ_o"]
    MO --> O["o = tanh(u), u ~ N(μ_o, σ_o)"]
    O --> C["o³ (new: aim response on the jump)"]
    C --> L["HeadingLead: lead += 180°·o³, wrapped"]
    R["r³"] --> J["joystick x = clamp(r³ + lead / 18°)"]
    L --> J
    classDef new fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class C new
```

Legend: green = changed; the rest unchanged (`arenai_agent/src/agents/heading_lead.cpp`, `HeadingLead::actuate`).

Credit at init (removal test of B, E2 / M53 form) depends on the spread of the realised jump. Prediction, assuming the
credit slope per degree of M53 (linear, sd 49.9°, +3.2 se): $z \approx 3.2 \cdot \mathrm{sd}(180°\tanh(u)^3) / 49.9°$.

| initial $\sigma_o$ | sd of $180°\,o^3$ | predicted E2 z | share of jumps > 30° |
|---|---|---|---|
| 0.3 (current common) | 11.6° | 0.75 | 0.04 |
| 0.5 | 31.8° | 2.04 | 0.22 |
| 0.7 | 52.4° | 3.36 | 0.38 |
| 1.0 | 77.8° | 4.98 | 0.54 |

`initial_sigma` is one scalar for every continuous axis (`init_log_sigma_output_weights`, `arenai_agent/src/networks/actor.cpp`).

## Validated pieces

- **P1 — cubic jump** $180°\,o^3$ (2026-12-12, « Saut cubique 180°·o³ »), all agents (B3 scope unchanged).
- **P2 — initial exploration of $o$**: common `initial_sigma` 0.3 unchanged (2026-12-12, « 0.3 commun, inchangé »;
  options put: $o$ alone at 0.7 / common 0.3 / common 0.7), with its prediction stated in the question: jump sd 12° at
  init, E2 predicted 0.75 se.

## Open pieces

- **B6 — tactical training** (G4): restate the validated protocol (variable: B cubic + P2; reference 571 `b38d906d`)
  after E2.

## Steps

1. Test first (`arenai_agent/tests/src/tests_utils/tests_heading_lead.cpp`): $o = 0.5$ adds $180° \cdot 0.125$ to the
   lead; $o = \pm 1$ still jumps 180°; $o = 0$ bit-identical to today.
2. `HeadingLead::actuate`: `leads[i] += PI * aim_response(cont_acc[i][4])`.
3. Docs, same commit: `docs/decisions.md` (amend the 2026-12-12 B row: cubic jump), `docs/neural_architecture.md`
   (the jump's response), `docs/ARCHITECTURE.md` if the actuator text names the response.
4. Skill `final-check`.
5. Evaluators below.

## Evaluators

Written before the code (M1):
- **E1 unit**: step 1 tests pass.
- **E2 credit at init** (launch ⟹ G7; known form M53: disposable smoke `save_0`, sampled probe, side 300, 32 episodes,
  scratch `e2_credit.py` of M53): slope of $\mathrm{gae}_t + c\,F_t$ on the realised $180°\,o^3$ signed toward the
  off-field nearest > 2 se ⟹ B keeps its credit under the cubic jump; ≤ 2 se ⟹ report before any G4 question (predicted at P2's value: 0.75 se).
- **E4 holding at init vs linear** (same export): jump sd near a target within 5° (realised $|\Delta\psi|$ from $o$)
  < 1° under the cubic jump at the trained σ scale — read on the probe's `act_canon_o` column.
- **E3 game** (M7): only a game match judges the trained run (B6).

## Out of scope

- Improving holding below the 1.6° reading bound (fine-bearing perception, no candidate passes its removal test).
- Trigger waste (off-axis shots), which empties the reserve (M54).
