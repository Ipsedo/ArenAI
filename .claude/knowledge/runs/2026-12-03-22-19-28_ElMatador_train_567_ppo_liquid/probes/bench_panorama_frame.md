# Bench: canon-frame vs chassis-fixed panorama under a weak policy-gradient signal (567 save_32)

| field | value |
|---|---|
| question | developer's idea (2026-12-05): fix the panorama to the chassis instead of the gun. Does that let a weak PG signal teach the panorama encoder the side of an off-field enemy? |
| data | probe `--panoramas` export (new, `arenai_agent/probe/probe.cpp`), s32, side 500, 8 episodes, every 5 decisions: 19 744 panoramas; off-field (\|yaw\| ≥ 40°) nearest < 200 m: train 7 993 (episodes 0–5), test 2 241 (episodes 6–7) |
| chassis frame | export rolled by the gun yaw ψ; sign chosen by stability of successive panoramas: L1 canon 9.12, chassis −ψ 7.13, +ψ 11.92 (−ψ kept) |
| bench | `.claude/skills/rl-hypothesis/scripts/bench_panorama_frame.py`: agent's PanoramaEncoder from scratch + MLP on [encoding, cos ψ, sin ψ]; one-step bandit, s = sign(yaw), σ 0.5, r = −½(a − s)²; A = ρ·dense + noise; 834 k decisions, Adam 2e-3, batch 256; accuracy of sign(μ) on test |
| run | 2026-12-05 07:52–08:42 (50 min; launched ≈ 01:28, start delayed for an unknown reason), GPU shared with training 567 (allocator OOM warnings, runs completed) |
| rule (written before) | chassis > canon beyond seed spread and > 0.55 at low ρ ⟹ frame matters; both ≈ 0.50 ⟹ refuted. ρ 1 must learn, else the bench is invalid |

Accuracy, test, bands 0–60 / 60–100 / 100–200 m (n 518 / 1024 / 699; binomial sd 0.016–0.022). ρ measured = corr(A, ξ·s).

| frame | ρ set (measured) | seed 0 | seed 1 |
|---|---|---|---|
| canon | 1 (0.37) | 0.56 / 0.47 / 0.59 | — |
| chassis | 1 (0.40) | 0.54 / 0.56 / 0.61 | — |
| canon | 0.05 (0.045) | 0.54 / 0.55 / 0.54 | 0.57 / 0.58 / 0.56 |
| chassis | 0.05 (0.046) | 0.51 / 0.54 / 0.51 | 0.63 / 0.53 / 0.52 |
| canon | 0.015 (0.014) | 0.54 / 0.57 / 0.54 | 0.46 / 0.43 / 0.45 |
| chassis | 0.015 (0.014) | 0.53 / 0.59 / 0.51 | 0.41 / 0.53 / 0.44 |

- **Bench invalid: the ρ 1 control does not learn** (0.47–0.61 vs 0.82 / 0.75 / 0.65 for banc_bandit 2026-11-26 at ρ 1).
  Two candidate causes, not separated: (a) overfitting — 7 993 training panoramas seen ≈ 104 times, vs 19 200 then; train
  accuracy not recorded; (b) the "dense" advantage only reaches corr 0.37–0.40 with ξ·s (the ½σ²(ξ² − 1) term), so ρ 1 is not
  the dense reference of the old bench.
- Low-ρ rows: chassis − canon differences all inside the seed spread (seed 1 vs 0 up to ±0.12); nothing can be concluded on the
  frame.
- Next: fix the reference (A = ξ·s scaled at ρ 1, record train accuracy, more panoramas or fewer epochs) before any frame verdict.

## Second run (2026-12-05 08:57–09:50): A = ρ·ξs + noise, train accuracy recorded

Files `outputs/train_567_ppo_liquid/features/bench_frame2_{rho1,low}.csv`. Train accuracy on 2 000 training panoramas; test
bands 0–60 / 60–100 / 100–200 m; end of training (834 k decisions).

| frame | ρ | train | test |
|---|---|---|---|
| canon | 1 | 0.66 (0.65 from 208 k) | 0.51 / 0.54 / 0.55 |
| chassis | 1 | 0.65 | 0.53 / 0.55 / 0.54 |
| canon / chassis | 0.05, both seeds | 0.59–0.60 | 0.537 / 0.572 / 0.545 = majority class |
| canon / chassis | 0.015 | 0.40–0.59, oscillating | 0.38–0.57 |

- **Still invalid**: with the exact gesture signal (ρ 1) the encoder fits only 0.65 of its own training panoramas, flat from
  208 k. At ρ 0.05 every run outputs one constant sign (test = class prior to three decimals).
- Cause found in the bench: A = ξs carries no restoring term in μ, so the loss −A·ξ·μ/σ is linear and unbounded in μ; the head
  drifts to one saturated sign. The first run's dense advantage had the restoring term but did not reach corr 1 with ξs.
- Labels checked by eye (scratchpad `pano_check.png`, 6 panoramas, nearest < 50 m at 90–115°): the enemy sits at column
  W/2 − yaw·W/360 in 4 / 6, hidden by relief in 2 / 6 ⟹ export and label convention are right; line of sight not filtered.
- Successive exports of one tank (every 5 decisions) are near duplicates: effective sample ≪ 7 993.
