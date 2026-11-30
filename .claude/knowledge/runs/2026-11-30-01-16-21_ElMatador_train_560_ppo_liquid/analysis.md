# train_560_ppo_liquid — CSV analysis at 385 k (running)

- Agent ppo_liquid, launch 2026-11-30 01:16, last row 06:48, index 385 k, 69.5 k steps/h (2.22 M tank-steps/h), 32 tanks.
- Effective commit `8be10f68` (high confidence: clean tree at launch, no commit within 90 min, config = defaults).

## What this run tests

Reward shaped by a hit-probability potential, $r'_t = r_t + \gamma P(s_{t+1}) - P(s_t)$, potential ended on GAE cuts;
aim-mask supervision removed. Plan: `.claude/plans/2026-11-30_aim-potential-reward-no-mask.md`.
CSV `r` stays the event reward (comparable across runs).
**Confounded** against every reference: vs 558 (same 4-block vision) = potential + aim mask removed; vs 557 (no mask)
= potential + vision 7 → 4 blocks (`vision_channels`, `group_norm_nums`). No single-variable reference exists.

## CSV reading (equal D)

D milestones identical to 557/558 up to D 650 @ 267 k (curriculum promotes at its maximal rate there). Then:

| D 650 / phase | 557 | 558 | 560 |
|---|---|---|---|
| index leaving D 650 | **281 k** | **281 k** | not left at 385 k (+104 k) |
| hit (D 650) | **0.219** | 0.183 | 0.104 |
| kill (D 650) | **25.8** | 12.8 | 16.0 |
| fire (D 650) | 0.55 | 0.81 | **0.98** |
| Hd (D 650) | 0.37 | 0.24 | 0.56 |
| miss m (D 650) | 61 | **23** | 45 |

D 400-550: hit 0.14 → 0.10 (557 0.17-0.18, 558 0.16 → 0.13); kill 22-23 (557 27-28, 558 20-23); miss 32 → 49 m
(558 30-35, 557 49-66); Hc reaches −1.13 at D 550 (558 −0.73).
`aim_p` (mean P per decision): 0.022-0.024 at D 250-350, 0.007-0.008 from D 450, 0.005-0.008 at D 650.
Last slice (346-385 k, D 650): hit recovers 0.099 → 0.129 (last row 0.148), kill 15 → 19, ev 0.57, fire 0.87.

## Diagnosis

- Established (beyond the ±30 k milestone floor): curriculum stall at D 650 for ≥ 104 k decisions where 557/558 left
  it in 14 k; hit below both references at every D ≥ 400.
- Within noise / undecided: miss between 557 and 558 (each reference differs in vision); trigger not collapsed at D 650
  (Hd 0.56, fire 0.98) — consistent with a potential that rewards aiming, but also with a policy still at an earlier
  stage. Recovery of the last slice: one slice, not established.
- Cause of the lag not attributable (confounded). Small potential: $\bar P \approx 0.006$ beyond D 450, i.e. its
  per-step differences are 1-2 orders below $r_{hit}$ scale; whether it moves the advantage at 100-200 m is E2 on a save.

## Options and markers

- E4 (plan): `game-match` s11 and s14 vs 558 s11/s14 and 557 s14 (M7: only game outcomes judge).
- E2/E3 on s14: probe export + `reward_landscape.py` with shaped reward — shaped one-step credit at 100-200 m ≥ 0.05?
- Markers: D 700 reached before ~420 k (else stall confirmed ≥ 150 k); hit ≥ 0.15 at D 650; Hd not falling to 0.24
  (558 collapse) by s21.
