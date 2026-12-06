# train_567_ppo_liquid — probe save_7 (sides 250 / 444) vs 565 s7 / 566 s7

| | |
|---|---|
| save / index | save_7, 189 k; frontier at bin 1 (334–445) since 105 k, teacher share bin 1 0.30–0.54 |
| references | 565 s7 (189 k, side 250 only), 566 s7 (189 k, linear bin 0 250–444 + far bins) — same probe, same sides (`runs/…565…/probes/save_7.md`, `runs/…566…/probes/save_7.md`) |
| binary | `build/arenai_agent/arenai_agent_probe`, built 2026-12-03 20:12 at `579eab76`; no inference diff vs run code `1d6d7c31` |
| mode | 4 episodes per side, stochastic, 32 tanks, shells 10 / +2 per hit / max 30, GPU shared with running training 567; 2 min total (announced ≈ 6) |
| purpose | plan `frontier-curriculum` E4, second half; launch requested by the developer in chat 2026-12-04 |

Decision rule written before the launch: confirmed if hit/shell ≥ 0.30 at 250 and > 0.15 at 444;
refuted if ≤ 0.243 at 250; else undecided.

## Summary (bold = best of the three at that side)

| side | run | hit/shell | h < 5° | p_al / p_off | turret < 5° | σ canon x / y (p50) | %emptied | %disarmed | shots/tank/s |
|---|---|---|---|---|---|---|---|---|---|
| 250 | 567 s7 | **0.382** | **0.473** | 0.81 / 0.27 | 0.443 | **0.152 / 0.153** | **0.63** | **0.34** | 1.48 |
| 250 | 565 s7 | 0.333 | 0.434 | **0.82** / 0.47 | **0.466** | 0.220 / 0.192 | 0.82 | 0.51 | 1.23 |
| 250 | 566 s7 | 0.243 | 0.318 | 0.60 / 0.45 | 0.444 | 0.267 / 0.214 | 0.93 | 0.62 | 0.94 |
| 444 | 567 s7 | **0.239** | **0.339** | 0.67 (n 8) / 0.26 | **0.533** | **0.101 / 0.104** | **0.91** | **0.64** | 0.76 |
| 444 | 565 s7 | 0.186 | 0.254 | 0.79 (n 17) / 0.45 | 0.493 | 0.187 / 0.165 | 0.98 | 0.78 | 0.62 |
| 444 | 566 s7 | 0.119 | 0.179 | 0.66 (n 26) / 0.44 | 0.476 | 0.284 / 0.234 | 1.00 | 0.76 | 0.70 |

p_off column: lower is better (unbolded, mixed with p_al). p_al at 444 rests on n 8–26: noise.

## Reading (train rules, indicators — no game verdict)

- E4 verdict: **confirmed** — 0.382 ≥ 0.30 at 250, 0.239 > 0.15 at 444. Binomial se ≈ 0.009
  per cell (3 007 / 2 234 shells); 567 − 565 = +0.049 / +0.053 ≈ 5 se. One seed per run (564 / 565
  showed an 84 k seed spread on the D 300 milestone): the gap over 565 is established for these
  two checkpoints, not for the method across seeds.
- Instrument check: side 250 0.382 vs CSV hit 0.32 at 180–195 k (mixed 250–445 sides) —
  consistent with hit/shell falling with side.
- Where 567 gains: the trigger. Off-axis p_fire (≥ 20°) 0.27 / 0.26 vs 0.47 / 0.45 for 565 and
  0.45 / 0.44 for 566 ⟹ fewer wasted shells (shots ≥ 20° hit 0.08 / 0.03); deterministic
  off-axis 0.13 / 0.11. Narrower canon σ (0.10–0.15 vs 0.19–0.22). Reserve held longer at 250
  (emptied 0.63 vs 0.82, disarmed 0.34 vs 0.51).
- Aim (turret < 5°) not different at 250 (0.44 vs 0.47), better at 444 (0.53 vs 0.49) — the
  side 444 is in 567's training distribution (bin 1), not 565's.
- Unchanged problem: at 444 the reserve is still emptied in 91 % of tank-episodes (median 4.6 s),
  disarmed 64 % of decisions.

## Turret sweep (offline, from the probe CSVs)

One direction = per tank-episode, share of armed-or-not decisions (step ≥ 10) whose $\mathrm{sign}(\mu_{canon\_x})$ equals
the tank-episode majority sign, pooled; reproduces the recorded 564 s8 values (0.61 / 0.66 / 0.79 vs 0.60 / 0.65 / 0.79).
Random reference 562 s0 0.56.

| probe | side 250 | side 444 | tanh median \|μ canon_x\| 250 / 444 |
|---|---|---|---|
| 567 s7 | 0.65 | 0.62 | 0.27 / 0.26 |
| 565 s7 | **0.55** | **0.55** | 0.28 / 0.28 |
| 566 s7 | **0.55** | **0.55** | 0.17 / 0.16 |

Context: 565 s15 0.62 / 0.65 at 400 / 707; 564 s8 0.61 / 0.66 / 0.79 at 300 / 550 / 1000; 562 0.89–0.92 at s9–s15.
567 s7 has a weak one-directional bias (≈ 564 s8 and 565 s15 levels), none at 565 / 566 s7; far from 562's sweep.
The sweep grew with side and D in 562 / 564: re-measure at s15 and at sides ≥ 595.

## Next

- Game verdict only via `game-match` once bin 3 (595–794) is open, against 565 s15 (plan E4).
- Probe sides 595 / 794 on the save after bin 2 opens: whether bin-1 practice transfers outward.
