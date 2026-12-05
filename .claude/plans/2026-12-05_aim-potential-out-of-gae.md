# Plan — aim potential shaping out of the GAE (one-step credit)

## Status

`validated` — 2026-12-05. The developer decided: « je suis chaud de faire un entrainement de 0 avec pas de GAE pour le
potential reward, kill celui en cours et passons en mode conception pour le faire ». Run 567 stopped ≈ 11:45
(last save_52). Every piece answered (below); nothing open.

## Why

Symptom: the actor's panorama encoder does not encode enemies, the turret ignores the panorama.
- 562 s15 and 567 s32: swapping panoramas between tanks leaves turret command and time on target unchanged
  (`.claude/knowledge/runs/2026-12-03-22-19-28_ElMatador_train_567_ppo_liquid/probes/save_32_swap_panorama.md`).
- 562 s15: actor panorama encoding decodes gun heading AUC 0.95, enemy side 0.47–0.50 (= untrained).
- Not a gradient blockage (567 s0→s32): actor panorama encoder weight drift 0.18 (vision 0.28), liquid input
  weights on the panorama block ×1.9 like vision (scratchpad scripts, figures in 567 `run.md`).
- Perception capable: encoder from scratch, one label per 5.6° bearing column, 29 k panoramas of 567 s32:
  AUC 0.93 / 0.94 / 0.80 / 0.62 at 0–60 / 60–100 / 100–200 / 200–400 m, random 0.50–0.61
  (`.claude/skills/rl-hypothesis/scripts/bench_panorama_columns.py`, `probes/bench_panorama_capacity.md`).
- Cause: no credit for turning toward an off-field enemy. Critic-free replay on 567 s32, 20 episodes, side 500
  (`outputs/train_567_ppo_liquid/probes/save_32_side500_colexport*`), corr(turret noise toward nearest < 100 m,
  credit), bands 30–90° / 90–180°, noise ≈ 0.008 / 0.006:
  - code (shaping inside GAE, λ 0.95, scale 0.3): −0.009 / +0.002; ceiling at infinite scale −0.003 / +0.013;
  - shaping with its own λ_P, shot rewards at λ 0.95, infinite scale: λ_P 0 **+0.047** / +0.029,
    0.3 +0.040 / +0.033, 0.5 +0.030 / +0.032, 0.8 +0.011 / +0.025;
  - λ_P 0 by scale c (× 0.3): 30 +0.007 / +0.011, 100 +0.029 / +0.023, 300 +0.042 / +0.028
    (`.claude/skills/rl-hypothesis/scripts/potential_scale_replay.py`). Critic-free: the critic removes part of
    the shot noise in training, so the scale needed there is lower, by an unmeasured factor.
- With the s32 critic corrected to the shot-only value $V + P/\sigma$ (`critic_scale_replay.py`), GAE λ 0.95 of
  shot rewards + c F one-step, 30–90° / 90–180° / 5–30°: c 1 +0.002 / +0.007 / +0.018, 30 +0.014 / +0.014 / +0.039,
  100 +0.032 / +0.024 / +0.060, 300 +0.044 / +0.029 / +0.065; per-step sd shot advantage 0.179 vs F 0.0047 at c 1
  (c F / shots: 0.8× at 30, 2.6× at 100, 7.8× at 300). Hit rewards 0.3–0.6 raw, kill ≈ 1.3.
- Refuted the same day: distance-weighted mean over enemies in sight (1/d, 1/d², softmax T 5–40 m) — never above
  the nearest-enemy potential (`weighted_potential_replay.py`).

## Design

```mermaid
flowchart LR
  E[event reward r] --> S[return scaler /σ] --> D["δ = r̃ + γV' − V"] --> G["GAE λ 0.95"] --> SUM(("+")) --> N[normalise] --> PG[policy loss]
  P[aim potentials P, P'] --> F["F = γP'(1−e) − P"] --> FS["c·F / σ"] --> SUM
  G --> RET["return = GAE + V"] --> VL[value loss]
  classDef new stroke-dasharray: 4 3
  class F,FS new
```
Legend: dashed = new path; the critic (value loss) no longer sees the shaping; F enters the advantage after the
GAE, one step only.

$$\hat A_t = \operatorname{norm}\Big(\sum_l (\gamma\lambda)^l \delta_{t+l} + c\,\frac{F_t}{\sigma_R}\Big),\qquad
\delta_t = \frac{r_t}{\sigma_R} + \gamma V(s_{t+1})(1-e_t) - V(s_t),\qquad F_t = \gamma P_{t+1}(1-e_t) - P_t$$

$r_t$ event reward, $\sigma_R$ return-scaler sd, $V$ critic of the event return only, $e_t$ episode cut
(death or truncation), $P_t = 0.3\,q_{t}$ aim potential of the nearest living enemy in line of sight (code),
$c$ scale, norm = the existing advantage normalisation. Value target $R_t = \sum_l(\gamma\lambda)^l\delta_{t+l} + V(s_t)$.

Property to state to the developer: with an exact critic of the shaped return, potential shaping adds nothing to the
advantage (Ng 1999: $V^F = -P$). Out of the GAE and out of the critic, $c F_t$ is a myopic term that rewards the
immediate rise of the aim quality: it changes the optimised objective (no longer policy-invariant), weighted by c.

Shared surface (G1, `design-gate`): `AbstractStepCollector::on_transition(rewards, done, truncated)`
(`arenai_agent/src/agents/step_collector.h`, implemented by 4 collectors, called by `train.cpp`, 3 probes,
4 test files) must carry F apart from r; `AimPotentialShaping::shape` returns r + F today.

## Validated pieces

- λ_P = 0 for the shaping (developer, 2026-12-05: « pas de GAE pour le potential reward »); fresh training.
- G3 where F enters: advantage only, one step; the critic learns the shot return only (2026-12-05, « Avantage seul »).
- G3 scale: c = 100 (2026-12-05, « c = 100 », after the critic replay above).
- G3/G2 agents: ppo_liquid, ppo, ppg; sac keeps r + F in its reward (2026-12-05, « ppo_liquid, ppo, ppg »).
- G2 c is an agent CLI option `--aim_shaping_scale` of ppo, ppo_liquid, ppg, default 100, in config.json and
  `docs/USAGE.md` (2026-12-05, « Option CLI d'agent »).
- G1 collector (2026-12-05, « Opérande séparé »), exactly:
  ```cpp
  // step_collector.h
  virtual void on_transition(
      const torch::Tensor &rewards, const torch::Tensor &aim_shaping,
      const torch::Tensor &done, const torch::Tensor &truncated) = 0;
  // aim_potential_shaping.h
  // [N, 1] life ends, [N] potentials; returns gamma * next * (1 - end) - previous
  torch::Tensor shape(
      const torch::Tensor &life_ends, const torch::Tensor &next_potentials);
  ```
- G1 units of F (2026-12-05, « Méthode pure »), exactly:
  ```cpp
  // return_scaler.h
  // values divided by the return sd, statistics unchanged
  torch::Tensor in_return_units(const torch::Tensor &values) const;
  // aim_potential_shaping.h
  AimPotentialShaping(float gamma, float scale);
  ```
  c lives in `AimPotentialShaping` (shape returns c · F); each GAE trainer:
  advantages = GAE(shots) + `return_scaler->in_return_units(rollout aim shaping)`, then the existing normalisation;
  returns = GAE(shots) + V.
- G4 tactical training rule (2026-12-05, « Valider la règle »): see Evaluators.

## Open pieces

None.

## Steps

1. `AimPotentialShaping(gamma, scale)`: `shape(life_ends, next_potentials)` returns scale · F; metric `aim_p` kept.
2. `on_transition(rewards, aim_shaping, done, truncated)` in the 4 collectors; the `*InputStep` / rollout of
   ppo, ppo_liquid, ppg store aim shaping per step; sac stores rewards + aim_shaping.
2b. `ReturnScaler::in_return_units` (const, divides by sqrt(var + EPSILON)).
2c. `--aim_shaping_scale` (default 100) in the hyperparams of ppo, ppo_liquid, ppg; factories pass it to
   `AimPotentialShaping`; sac's factory (`sac_factory.cpp`, builds its own) passes scale 1: sac unchanged, as validated.
3. `compute_gae` of each GAE trainer: advantages per the formula; returns from event GAE only.
4. `train.cpp`: pass r and F separately.
5. Probes / tests calling `on_transition`: updated; test: with c F and λ = 0 on a synthetic rollout, advantage
   before normalisation = GAE(event) + cF/σ, value target unchanged by F.
6. `docs/ARCHITECTURE.md` (reward sequence diagram, collector, shaping formula), `docs/decisions.md` row,
   `docs/USAGE.md` (`--aim_shaping_scale`, its default).
7. `final-check`; disposable smoke run in scratchpad (no NaN, save loads, probe reads it).

## Evaluators

- Done before coding: critic replay (Why) chose c = 100.
- Smoke run in scratchpad after `final-check`: no NaN, CSV `aim_p` alive, save loads in the probe.
- Tactical training (G4, the developer launches it from the binary of the commit; never launched by Claude):
  hypothesis « with the aim shaping out of the GAE (c = 100) the panorama learns to locate enemies and the turret
  reads it »; single variable vs 567 (no training-code diff since `1d6d7c31` besides this plan); one seed.
  Read at the save with the same index as 567 s25, then s32, side 500:
  1. probe with `--swap_panorama`: turret<5° share or one-sign command changes beyond the episode spread ⟹ panorama
     read; unchanged ⟹ not read;
  2. actor panorama encoding, side of the off-field nearest < 100 m (`panorama_bearing_decoding.py`, probe
     `--panorama_features`): AUC ≥ 0.65 ⟹ learned, ≤ 0.55 ⟹ not (567: 0.47–0.50);
  3. `game-match` vs 567 s32, bad news first.
  Stop: not read and not learned at the s25-index save ⟹ refuted, stop. Cost ≈ 0.7 h per save (567), ≈ 18 h to s25.

## Out of scope

The profile shape g (flat slope at large angles), the λ of the event rewards, panorama supervision (refused
2026-12-01), the curriculum.
