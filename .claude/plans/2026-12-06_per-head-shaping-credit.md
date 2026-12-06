# Plan — per-head credit of the aim shaping (PPO family)

## Status

`validated`, 2026-12-06. Decided by the developer: direction « B : crédit par tête » — the aim shaping $cF$ enters
only the surrogate of the heads whose action changes $F$; fire and zoom are trained on the event advantage alone,
with their own PPO ratio. Every design piece validated (below); only the G4 tactical training is open.

## Why

- Run 568 (`outputs/train_568_ppo_liquid`, `801b4d17`, shaping one-step out of GAE, $c = 100$, one advantage
  shared by every head, one joint ratio). Offline on probe exports s3 / s11 side 500
  (`outputs/train_568_ppo_liquid/probes/save_{3,11}_side500{,_rewards}.csv`,
  `.claude/skills/rl-hypothesis/scripts/adv_share.py`; event GAE rebuilt from the probe value × fitted
  $\sigma_R$ 2.9 / 3.6): $cF$ = 0.90 / 0.86 of Var($\hat A$), corr(event GAE, $cF$) 0.03 / 0.04 ⟹ after
  normalisation the event credit weighs ×0.29 / ×0.34. $F$ does not depend on the fire or zoom action ⟹ for
  those heads $cF$ is pure noise: their only credit is diluted ×0.34 (structural).
- Lowering $c$ trades the two credits (fire/zoom weight ×0.77 at $c$ 30, but turret credit toward an off-field
  enemy +0.014 vs noise 0.008 in the 567 s32 critic replay, +0.032 at $c$ 100) — a coefficient, not a removal of
  the cause (M6). Refused as the remedy by the developer on 2026-12-06 (chose B).
- Game symptom the remedy targets (prediction, not established cause): 568 s11 / s13 dump the reserve
  (dry at 10 s 0.84 / 0.85 vs 567 s32 0.32); CSV `Hd` ≈ 0.56 = H(zoom) 0.59 (p_zoom 0.71) + fire, episodes 27 s.
  567's lower `Hd` (0.35) came with a stingy trigger (p_fire armed 0.07–0.25), not a game gain.

## Design

```mermaid
flowchart LR
  E[event GAE] --> ND[norm] --> SD["clip surrogate, ratio ρ_disc (fire, zoom)"]
  E --> SUM(("+")) --> NA[norm] --> SA["clip surrogate, ratio ρ_aim (canon, dir)"]
  F["c·F / σ_R"] --> SUM
  SD --> L[actor loss]
  SA --> L
  classDef new stroke-dasharray: 4 3
  class ND,SD,SA new
```
Legend: dashed = new; solid = unchanged. The critic still learns the event return only.

$$L = \mathbb E\Big[\sum_{g\in\{\mathrm{aim},\,\mathrm{disc}\}}\min\big(\rho_g\hat A_g,\ \mathrm{clip}(\rho_g,1-\epsilon,1+\epsilon)\hat A_g\big)\Big] + \text{entropy bonus}$$
$$\rho_g=\exp\Big(\sum_{k\in g}\log\pi_k(a_k|s)-\log\pi^{old}_k(a_k|s)\Big),\quad \hat A_{\mathrm{disc}}=\mathrm{norm}(\mathrm{GAE}),\quad \hat A_{\mathrm{aim}}=\mathrm{norm}\big(\mathrm{GAE}+cF/\sigma_R\big)$$

$g$ head group; $k$ a head of the group (continuous heads: Gaussian-tanh; discrete: Bernoulli, masked as today);
$\epsilon$ = `clip_epsilon`; GAE = event GAE λ 0.95 in return units; $F_t=\gamma P_{t+1}(1-e_t)-P_t$, $c$ =
`--aim_shaping_scale`; norm = existing `normalized` over live transitions. Factorised policy ⟹ the joint
policy gradient is the sum of per-group gradients; each group only receives the advantage whose terms its action
can change.

Shared surface (G1): `ShapedAdvantages` / `shaped_advantages` in `arenai_agent/src/agents/ppo_objective.h`
(used by `ppo`, `ppo_liquid`, `ppg` trainers); `clipped_surrogate` unchanged, called once per group
(also used by `arenai_agent/probe/drive_cut_replay.cpp`). Trainer-private: `GaeResult`, `FlatRows`, rollout
chunks gain a second advantage tensor.

## Validated pieces

- 2026-12-06 direction B (« B : crédit par tête ») over lowering $c$.
- 2026-12-06 G3 groups (« canon + dir / fire + zoom »): aim = {dir_x, dir_y, canon_x, canon_y}, disc = {fire, zoom}.
- 2026-12-06 G3 KL stop (« KL joint inchangé »): $\rho=\rho_{aim}\rho_{disc}$, estimator $\rho-1-\log\rho$, `KlStop` unchanged.
- 2026-12-06 G2 agents (« ppo, ppo_liquid, ppg »): replaces the shared advantage, no option; sac unchanged.
- 2026-12-06 G2 metric (« Moyenne des deux groupes »): CSV `clip` = mean of the two groups' clipped fractions.
- 2026-12-06 G1 signature (« Avantages + surrogate groupé »), exactly:
  ```cpp
  struct ShapedAdvantages {
      // [T, nb_tanks, 1] normalised event GAE plus the one-step aim shaping
      torch::Tensor aim_advantages;
      // [T, nb_tanks, 1] normalised event GAE
      torch::Tensor discrete_advantages;
      // [T, nb_tanks, 1] value targets of the event return only
      torch::Tensor returns;
  };

  ShapedAdvantages shaped_advantages(
      const torch::Tensor &event_advantages, const torch::Tensor &aim_shaping_in_return_units,
      const torch::Tensor &values, const torch::Tensor &valids);

  struct HeadGroup {
      // [N, 1]
      torch::Tensor log_probs;
      torch::Tensor old_log_probs;
      torch::Tensor advantages;
  };

  struct GroupedSurrogate {
      // [N, 1] sum of the groups' clipped surrogates
      torch::Tensor surrogate;
      // [N] sampled KL of the joint ratio
      torch::Tensor kl;
      // [N, 2] 1 where the group's ratio is clipped
      torch::Tensor clipped;
  };

  GroupedSurrogate grouped_clipped_surrogate(
      const HeadGroup &aim, const HeadGroup &discrete, float clip_epsilon);
  ```
  `clipped_surrogate` unchanged (still used by `arenai_agent/probe/drive_cut_replay.cpp`).

## Open pieces

- G4 tactical training: asked once the binary is ready (hypothesis, rule and stop in **Evaluators**); the
  developer launches it.

## Steps

1. `ppo_objective.{h,cpp}`: `ShapedAdvantages` per validated signature; tests in `arenai_agent/tests`
   (normalisation of each advantage, event-only returns).
2. `ppo_objective.cpp`: `grouped_clipped_surrogate` (clamp each group log-ratio as `clipped_surrogate` does);
   tests.
3. `ppo_liquid` trainer: carry both advantages through `GaeResult` / chunks / `FlatRows` and the KL breakdown
   (`liquid_ppo_trainer.cpp:250-265`); split log-probs into the aim group (continuous heads, sum over dims) and the
   discrete group (Bernoulli heads, masked); `grouped_clipped_surrogate`; `clip` = mean of `clipped`.
4. Same for `ppo`, `ppg` trainers.
5. Probes / replays reading `ShapedAdvantages` or trainer advantages compile (grep `\.advantages`).
6. Docs: `docs/decisions.md` row; `docs/ARCHITECTURE.md` if the trainer flow diagram shows the advantage;
   `docs/neural_architecture.md` if it describes the loss.
7. `final-check`; disposable smoke run (scratchpad, few minutes, no NaN, save loads).

## Evaluators

- Fast, before training (free, offline): unit test — with $c=0$ both group advantages equal the old one and the
  summed surrogate equals the joint one at ratio 1 (gradient identical at the first step).
- Tactical training (G4): 568 + this change only, same seed policy, $c$ 100, reference 568. Hypothesis: the
  diluted fire credit causes the reserve dump. Decision rule at equal index (s11 ≈ 306 k, s13): game-match
  dry at 10 s < 0.6 at side 500 and kills/tank ≥ 568 within sd ⟹ confirmed; dry ≥ 0.8 ⟹ refuted (dilution not
  the dump's cause); between ⟹ undecided. Indicators: probe trigger ratio aligned/off vs 568 s11 1.65, `Hd`,
  turret<5° not below 568 s11 0.57 − sd (aim credit unchanged by construction). Stop at s13 if refuted.

## Out of scope

- The value of $c$; per-head critics; sac (keeps $r+F$); the panorama reading.
