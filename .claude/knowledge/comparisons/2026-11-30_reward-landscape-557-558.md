# Reward diagnosis — what the event reward says per state (557 without aim mask, 558 with)

Runs: 557 (s14, s21; panorama mask, PG-only main CNN), 558 (s14, s21; + aim mask). 2026-11-30.
Trigger: the developer — the panorama and the aim mask « cachent un problème de modélisation dans le
reward »; diagnose the reward, propose remedies, to be tested with the aim mask removed.

Reward read in the code (`jolt_enemy_tank.cpp`, `train_environment.cpp`, tree `18b477e0`):
3 × damage fraction of each landed shell (one hit = +0.3) + 1 per kill − 1 × damage fraction
received (−0.1 per hit) − 1 at death − 0.25 at empty reserve (truncation + respawn, curriculum only:
0 in the probe). Economy 10 / +2 per hit / 30. Shell 250 m/s.

Instrument: `.claude/skills/rl-hypothesis/scripts/reward_landscape.py <probe prefix>` on existing
stochastic probe exports (train rules, 32 tanks, 4 episodes, no empty penalty). G = undiscounted
reward over the next 50 decisions (5 s) of the same life; se by bootstrap over tank-episodes;
bands on the enemy closest to the gun axis (`best_angle`, `best_distance`).

## Facts (side 1000 unless stated)

| | 557 s14 | 557 s21 | 558 s14 | 558 s21 |
|---|---|---|---|---|
| decisions with a nonzero reward | 1.2 % | 2.2 % | 1.6 % | 0.7 % |
| share of E[r²]: own hit/kill · received · death | 0.79 · 0.04 · 0.17 | 0.78 · 0.04 · 0.18 | 0.78 · 0.05 · 0.18 | 0.76 · 0.05 · 0.19 |
| armed decisions, on-axis enemy ≥ 100 m and ≥ 10° off | 68 % | 72 % | 58 % | 46 % |
| G there | +0.01 ± 0.01 | +0.04 ± 0.02 | +0.00 ± 0.01 | −0.00 ± 0.01 |
| armed decisions, on-axis enemy < 100 m | 5 % (15 % at side 550) | 7 % | 5 % | 8 % |
| G aligned < 3°: 50-100 / 100-200 / 200-400 m | 2.58 / 0.30 / 0.14 | 2.74 / 1.41 / 0.29 | 1.93 / 1.46 / 0.30 | 1.04 / 0.25 / 0.05 |
| G at 10-30°: 50-100 / 100-200 / 200-400 m | 0.13 / 0.01 / 0.03 | 0.33 / 0.12 / 0.08 | 0.20 / 0.05 / 0.00 | 0.00 / 0.01 / 0.01 |
| std of G in the ≥ 100 m cells | 0.4-1.0 | 0.7-2.2 | 0.4-1.9 | 0.2-0.7 |
| hit / shell at 100-200 / 200-400 / > 400 m | 0.05 / 0.02 / 0.04 | 0.14 / 0.02 / 0.05 | 0.22 / 0.08 / 0.12 | 0.12 / 0.09 / 0.08 |
| same, shells fired < 3° | 0.24 / 0.10 / 0.22 | 0.35 / 0.09 / 0.19 | 0.33 / 0.23 / 0.19 | 0.27 / 0.12 / 0.09 |
| shell price (slope of return-to-go on 1-12 shells) | 0.044 | 0.075 | 0.035 | 0.041 |
| break-even hit probability p* = π / (r_hit + 2π), r_hit 0.43-0.48 | 0.08 | 0.12 | 0.07 | 0.08 |
| fire → landing, median decisions (hits and misses), credit (γλ)^k < 100 / ≥ 100 m | 0.82-0.92 / 0.60-0.63 | 0.80-0.88 / 0.59-0.61 | 0.78-0.87 / 0.52-0.63 | 0.66-0.84 / 0.55-0.58 |

One-step credit of closing the angle, armed, error 3-30° (correlation of −Δangle with γV′−V of the
run's critic; with r + γV′−V):

| band | 557 s21 | 558 s14 |
|---|---|---|
| < 50 m | +0.35 (TD −0.14) | +0.22 (TD −0.11) |
| 50-100 m | +0.17 (TD +0.10) | +0.13 (TD +0.07) |
| 100-200 m | +0.02 (+0.03) | +0.02 (+0.01) |
| 200-400 m | +0.03 (+0.03) | −0.00 (−0.00) |
| > 400 m | +0.02 (+0.01) | +0.01 (+0.01) |

The critic orders the cells like the return in both lineages (V monotone in angle inside every band).

## Reading

Established:
- The reward speaks on 5-8 % of armed decisions at side 1000 (enemy < 100 m, aligned-vs-off contrast
  ≈ 2.5 for a std ≈ 2.3) and is flat within its standard error on 46-72 % of them (≥ 100 m, ≥ 10° off).
- The one-step credit of an aiming gesture is 0.13-0.35 below 100 m and 0.00-0.03 beyond, **with or
  without the aim mask**: the aim mask changes what the networks see, not what the reward credits.
- Not the cause: reward delay (hits land in 1-11 decisions, credit factor ≥ 0.52), variance from
  suffered damage and death (≤ 24 % of E[r²]).
- Far shots sit at the break-even of the shell price: 557 off-axis far shots are below it (0.01-0.03
  vs p* 0.08-0.12), aligned ones above (0.09-0.35); 558 s21 all far shots at 0.08-0.12 ≈ p*
  (0.10-0.15 once the 0.25 empty penalty, absent from the probe, is added: +0.025 per shell).
- 557 was still extending its reach when stopped: G aligned at 100-200 m 0.30 (s14) → 1.41 (s21),
  hit/shell there 0.05 → 0.14, trigger open — train rules only: under game rules s21 is not above s14 (same hits
  and kills, alive dry at 30 s 0.57 vs 0.30; `runs/…557…/matches/save_21.md`).

Inferred (chain, links measured separately, no intervention): the hit is the only aim-bearing event
and its angular half-width shrinks as atan(3.5 m / d) (2° at 100 m, 0.5° at 400 m) ⟹ value flat
outside ≈ 10° beyond 100 m ⟹ gesture credit ≈ 0 there ⟹ far behaviour set by noise and the entropy
terms ⟹ few far hits ⟹ far shots at the shell-price break-even ⟹ trigger closes at range ⟹ fewer
aim-bearing events. The spawn curriculum moves the mass of decisions into the flat zone (15 % of
armed decisions < 100 m at side 550, 5-8 % at side 1000).

Limits: one seed per run; bands on the enemy closest to the gun axis (a nearer off-axis enemy may be
the real target); on-policy landscape (a policy that tracked far targets would raise it); Δangle
also moves when the on-axis enemy changes.

## Remedy families (reward side) and their status in `docs/decisions.md`

1. Potential on the hit probability of the theoretical shell, added to the reward in the single
   advantage (γP(s′) − P(s)): exists without firing, policy-invariant. Family removed 2026-11-22;
   in-reward trials 472 / 473 / 507 predate the image-lag fix (11-19); offline 2026-11-21: one-step
   ρ with the corrective gesture 0.05-0.18 vs events 0.00-0.01. Game evidence: 546 s20 (Φ₂ credit)
   not above 550 / 552.
2. Graded outcome of real shells (miss distance): event-only, ×25 more informative far shells in
   557 s14 (≈ 3 700 off-axis far shells vs ≈ 150 far hits), but exists only if shells leave and pays misses.
   Removed 2026-11-06.

Decision 2026-11-30 (G3, principle): family 1, potential P in the reward, tested on the 4-block CNN + spatial
softmax without the aim-mask supervision; plan `.claude/plans/2026-11-30_aim-potential-reward-no-mask.md`.
