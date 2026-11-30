# E2: credit of the yaw gesture under the old and the scale-free aim potential (561 save_33)

Evaluator E2 of plan `2026-11-30_aim-potential-scale-free` (2026-12-01). Train rules only (M7).

## Setup

- Checkpoint `outputs/train_561_ppo_liquid/save_33`, stochastic, side 1000, 4 episodes, 32 tanks,
  economy 10 / 2 / 30 from `config.json`, `--sightings`, run in parallel 00:17 → 00:21 (GPU
  shared with a panorama smoke/build in another worktree).
- **Old P**: `build/arenai_agent/arenai_agent_probe` (05a15b79; inference diff vs run commit
  bff34760 = an unused view-projection buffer only). Files `probes/save_33_side1000_e2old.*`.
- **New P**: probe of branch `worktree-agent-a4094e8f4a28d3f95` (68293724, `FiringSolution`
  potential; only `aim_potentials()` differs, no inference effect). Files `…_e2new.*`.
- The two binaries give two trajectories of the same policy, not the same states: each band is
  compared across two samples of one state distribution.
- Script `.claude/skills/rl-hypothesis/scripts/aim_credit_replay.py <prefix>`, γ 0.998.
  Population: armed decisions (can_fire, shells > 0, step ≥ 10), with a visible enemy, no
  done/truncated at t, same number of living enemies at t and t+1. Target = visible enemy of
  smallest |bearing| at t. Gesture = |bearing_t| − |bearing_t+1| (closing > 0). Credit =
  γ·aim_p(t+1) − aim_p(t). ρ = Pearson correlation; se = bootstrap over (episode, tank), 1000.

## Result

ρ(gesture, credit) by target distance × bearing (n in brackets: old / new):

| distance | bearing | ρ old | ρ new | credit/° old | credit/° new |
|---|---|---|---|---|---|
| < 100 | < 30° | 0.201 ± 0.018 | **0.561 ± 0.018** | 4.2e-4 | **2.0e-3** |
| < 100 | 30–90° | 0.075 ± 0.013 | **0.377 ± 0.036** | 4e-6 | **4.0e-4** |
| < 100 | > 90° | 0.030 ± 0.021 | **0.122 ± 0.054** | 6e-6 | **1.4e-4** |
| 100–200 | < 30° | 0.116 ± 0.023 | **0.605 ± 0.015** | 2.2e-5 | **1.9e-3** |
| 100–200 | 30–90° | 0.017 ± 0.006 | **0.394 ± 0.023** | 9e-7 | **4.2e-4** |
| 100–200 | > 90° | 0.009 ± 0.017 | **0.157 ± 0.030** | 2e-7 | **1.6e-4** |
| 200–400 | < 30° | 0.009 ± 0.005 | **0.595 ± 0.010** | 4e-6 | **1.9e-3** |
| 200–400 | 30–90° | −0.001 ± 0.007 | **0.339 ± 0.021** | −1e-7 | **3.8e-4** |
| 200–400 | > 90° | 0.031 ± 0.022 | **0.139 ± 0.022** | 8e-7 | **1.5e-4** |
| > 400 | < 30° | −0.010 ± 0.006 | **0.569 ± 0.011** | −4e-6 | **1.9e-3** |
| > 400 | 30–90° | −0.005 ± 0.019 | **0.353 ± 0.023** | −5e-7 | **3.9e-4** |
| > 400 | > 90° | 0.011 ± 0.009 | **0.131 ± 0.022** | 1e-6 | **1.3e-4** |

n per band 1 000–23 000; 137 085 (old) / 138 195 (new) transitions, 127 / 128 tank-episodes.
Mean aim_p: old 0.0000–0.014, new 0.10–0.20.

## Verdict against the plan's rule

- Prediction for the old potential holds: ρ 0.00–0.03 beyond 100 m and beyond 30°.
- New potential: ρ ≥ 0.3 in 8/12 bands (all < 90°); the credit per degree is the same at every
  distance (1.9–2.0e-3 under 30°, ≈ 4e-4 at 30–90°, ≈ 1.4e-4 beyond 90°): scale-free confirmed.
- **Rule « ≥ 0.3 in every band » not met**: the 4 bands > 90° give ρ 0.12–0.16 — above the 0.1
  failure threshold, so no return to pieces 2–4 by the rule; between 0.1 and 0.3 the plan gives no
  verdict.
- Cause of the weak > 90° bands, structural: the log profile gives $\partial g/\partial a =
  -1/(a\ln(\pi/\theta_0))$, so a degree closed at 120° is worth 1/13 of one at 9° (measured
  ratio 1.9e-3 / 1.4e-4 ≈ 13.6); the per-degree ρ also mixes the elevation term and the max
  switching to another enemy. Per halving of the error the credit is constant (0.0177), which is
  what piece 2 chose.

## Limits

- Target chosen on yaw among panorama-visible enemies; the new P counts any line of sight and the
  elevation term.
- Credit of the potential alone, not of the GAE advantage.
- Different trajectories for old and new (same policy).
