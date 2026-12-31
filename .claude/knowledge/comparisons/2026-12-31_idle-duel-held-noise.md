# Idle duel with images: a turret noise that swings the gun further brings the credit of the turn

2026-12-31, `idle_duel_016` (births drawn over the map), save_2 and save_5 (20 k and 50 k index), 18 816 duels born over 90° off, sampled
play, no training: a diagnostic, not a remedy. Rule written before the launch, reading repaired on the way (below):
`outputs/idle_duel_held_noise_2026-12-31/rule.md`, raw data beside it; arms W, L and Y, each with its own rule, in
`outputs/idle_duel_wide_noise_2026-12-31/`, `idle_duel_lasting_noise_2026-12-31/` and `idle_duel_yaw_lasting_noise_2026-12-31/`.

## Verdict

**With one draw of turret noise held 1 s, turning toward a target behind earns credit, and the duel pays it: +32.5 / +27.3 ± 3.3 in the duel as
trained, the strength of the agent that gets the angle as numbers and learns the turn (+32.3 / +18.2 ± 5.4). A noise three times wider,
redrawn at each decision, swings the gun as far and brings the credit too, weaker: +22.5 / +12.6 ± 3.2. With the trigger held the two are
equal (+16.0 and +18.1 told, ± 2.1). By the rules: the turret noise is the piece, the hold first, the width second (formulation gate).**

**The form a training can score (L: each draw keeps 0.82 of the previous one, on left-right and elevation) brings the credit, +23.1 / +17.8 ± 3.3,
but its duels earn less than with today's noise. The elevation is why: lasting on left-right alone (Y), the credit is there, +28.1 / +21.5 ± 3.3, and the
duel earns 0.155 against 0.094 for L (4.8 se), level with today's 0.145. Left-right alone is the form chosen for the training
(`docs/decisions.md`, 2026-12-31).**

## Credit

Strength (× 1000): draw × side of the target × advantage at the draw's first decision, summed over the draws started 90–170° off, over its own
noise, divided by the square root of the live decisions. Each draw is one term, whatever the hold. Told: the learner's advantage; paid: with λ = 1.

| arm | trigger | told | paid | se | gun arrived | duels |
|---|---|---|---|---|---|---|
| redrawn at each decision, learned spread | held | +3.5 | +2.1 | 2.0 | 0.57 | 1280 |
| A: held 1 s, learned spread | held | +16.0 | +10.0 | 2.1 | 0.68 | 1280 |
| C: redrawn at each decision, spread × 3 | held | +18.1 | +10.8 | 2.1 | 0.66 | 1280 |
| B: held 3 s, spread × 3 | held | +23.8 | +2.1 | 2.5 | 0.97 | 1920 |
| redrawn at each decision, learned spread | free | +9.5 | +7.0 | 4.5 | 0.11 | 1920 |
| **F: held 1 s, learned spread** | free | **+32.5** | **+27.3** | 3.3 | 0.14 | 3584 |
| W: redrawn at each decision, spread × 3 | free | +22.5 | +12.6 | 3.2 | 0.12 | 3584 |
| **L: AR(1), ρ 0.818, learned spread, left-right and elevation** | free | +23.1 | +17.8 | 3.3 | 0.11 | 3584 |
| **Y: AR(1), ρ 0.818, learned spread, left-right only** | free | +28.1 | +21.5 | 3.3 | 0.13 | 3584 |
| 012, angle as numbers, redrawn at each decision | free | +32.3 | +18.2 | 5.4 | 0.70 | 832 |
| 012, held 1 s | free | +62.0 | +49.4 | 7.0 | 0.68 | 512 |

By save, told / paid: A +14.1 / +12.5 and +17.9 / +7.7 (± 3.0); C +14.1 / +11.9 and +22.0 / +9.8 (± 3.0); F +27.7 / +22.2 and
+37.4 / +32.4 (± 4.6); W +4.5 / −3.5 and +39.8 / +28.0 (± 4.6);
L +20.0 / +14.7 and +26.2 / +20.8 (± 4.7); Y +14.2 / +12.0 and +42.0 / +30.9 (± 4.7).

In L and Y a term is the fresh part of the left-right draw, the only part the exact score of a steady push counts; the other arms' term is the whole draw.

| rule, in this order: passes at told ≥ 15, paid ≥ 8 and beyond 2 se | read | |
|---|---|---|
| null control beyond 2.5 se, or B swinging under 60° per draw: test at fault | +1.4 and +1.7 se; 185° / 125° | no |
| A passes: C and F with its setting | +16.0, +10.0 | **yes** |
| C passes: with the trigger held, the spread is enough | +18.1, +10.8 | **yes** |
| F told ≥ 15: the credit comes in the duel as trained | +32.5 | **yes** |

| rule of W, written before its launch, in this order | read | |
|---|---|---|
| null control beyond 2.5 se: test at fault | +5.9, 1.8 se | no |
| told + 2 se < 15: the hold alone | +28.9 | no |
| told ≥ 15, W − F above −2 se: as good, the width first | −10.0 for −9.2 | no |
| told ≥ 15, W − F at −2 se or lower: weaker, the hold first | −10.0 for −9.2 | **yes** |

| rule of L, written before its launch, in this order | read | |
|---|---|---|
| null control beyond 2.5 se: test at fault | −1.6, 0.5 se | no |
| told ≥ 15 and beyond 2 se: the form brings the credit | +23.1, 7.0 se | **yes** |

| rule of Y, written before its launch, in this order | read | |
|---|---|---|
| null control beyond 2.5 se, or the elevation's noise lasting: test at fault | +3.4, 1.0 se; correlation ≤ 0.012 | no |
| told + 2 se < 15: left-right alone loses the credit | +34.7 | no |
| Y − L beyond 2 se in the duel's reward, told ≥ 15: the lasting elevation costs and is not needed | +0.061, 4.8 se | **yes** |

Duel's discounted reward at save_2 / save_5: learned noise 0.045 / 0.246, F 0.056 / 0.339, W 0.029 / 0.244 (± 0.01 / 0.02),
L 0.028 / 0.161 (± 0.005 / 0.015), Y 0.054 / 0.256 (± 0.008 / 0.018). Mean of the two saves: learned noise 0.145 ± 0.013, F 0.198 ± 0.011, L 0.094 ± 0.008,
Y 0.155 ± 0.010; Y differs from L by the elevation alone.

The learned spread is 0.14 to 0.15 (0.08 to 0.09 at save_5, trigger held). A and C swing the gun as far over 1 s, by construction.

## Repair of the reading

The first reading weighed the rewards by a factor fitted on each export; with the trigger held it fell to −0.02 to 0.13 and the hits hardly
counted. It gave A +8.6 / −1.1, B +18.9 / −2.2: « undecided » by the rule. The factor saved with each checkpoint replaces it; thresholds unchanged.
C and F were played after the repair. The two earlier notes of the day are read again with it.

## Controls

- Advantage + critic value = scale × the duel's own discounted reward, to 1e-14.
- A reward of known size paid on draw × side: strength read 50.8 / 43.5 / 52.9 / 67.9, by hand 50.7 / 44.5 / 52.9 / 68.7 (A twice, B, 012).
- Null control, the critic's value before the draw acts in place of the advantage: A +3.0, B +4.2, C +1.4, F +0.3, W +5.9 (save_2 alone +13.4 ± 4.7), L −1.6, Y +3.4.
- Standard error by redrawing whole duels: 2.1–2.2 for A, 3.1 for F, 3.6–3.7 for L, 3.4–3.5 for Y.
- L and Y: the left-right draws found again from the commands alone, as a learner would, to 6e-5; correlation from one decision to the next 0.82.

## Limits

- One seed, two saves, a frozen agent: the credit appears; that a training learns the turn, or that the panorama does, is not shown.
- A passes told by 1.0, half a standard error; F and C, on fresh duels, do not rest on it.
- W − F passes its line by 0.8, a fifth of a standard error. The gap is all at save_2 (+4.5 against +27.7), where W's null control is off by 2.9 se;
  at save_5 the two are equal (+39.8 and +37.4).
- The elevation's cost is read on frozen agents: whether its lasting noise would teach the aim something in a training is not shown.
- Y earns less than F (−0.042, 2.8 se), both lasting on left-right alone: the shape in time counts too, not looked into.
- The credit counts each draw once, given the previous one. Scored as independent at each decision, as `533`–`537` were, it does not hold.
- The network answers the noise: at the learned spread its mean command undoes −0.5 to −1.0 of a held draw within 1 s (64 duels, lead).
- B: told without paid. A draw of 1 sd swings past the target; not looked into.

`ev=8d785e5e on=observation,network,loss,reward,spawn,distribution` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
