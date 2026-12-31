# Idle duel with images: a turret noise that swings the gun further brings the credit of the turn

2026-12-31, `idle_duel_016` (births drawn over the map), save_2 and save_5 (20 k and 50 k index), 8064 duels born over 90° off, sampled
play, no training: a diagnostic, not a remedy. Rule written before the launch, reading repaired on the way (below):
`outputs/idle_duel_held_noise_2026-12-31/rule.md`, raw data beside it.

## Verdict

**With one draw of turret noise held 1 s, turning toward a target behind earns credit, and the duel pays it: +32.5 / +27.3 ± 3.3 in the duel as
trained, the strength of the agent that gets the angle as numbers and learns the turn (+32.3 / +18.2 ± 5.4). Duration is not the cause: a
noise three times wider, redrawn at each decision, does as much with the trigger held (+18.1 / +10.8 against +16.0 / +10.0, ± 2.1). What
was missing is how far the noise swings the gun. By the rule: the piece is the size of the noise (formulation gate).**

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
| 012, angle as numbers, redrawn at each decision | free | +32.3 | +18.2 | 5.4 | 0.70 | 832 |
| 012, held 1 s | free | +62.0 | +49.4 | 7.0 | 0.68 | 512 |

By save, told / paid: A +14.1 / +12.5 and +17.9 / +7.7 (± 3.0); C +14.1 / +11.9 and +22.0 / +9.8 (± 3.0); F +27.7 / +22.2 and
+37.4 / +32.4 (± 4.6).

| rule, in this order: passes at told ≥ 15, paid ≥ 8 and beyond 2 se | read | |
|---|---|---|
| null control beyond 2.5 se, or B swinging under 60° per draw: test at fault | +1.4 and +1.7 se; 185° / 125° | no |
| A passes: C and F with its setting | +16.0, +10.0 | **yes** |
| C passes: the spread is enough, duration is not the cause | +18.1, +10.8 | **yes** |
| F told ≥ 15: the credit comes in the duel as trained | +32.5 | **yes** |

The learned spread is 0.14 to 0.15 (0.08 to 0.09 at save_5, trigger held). A and C swing the gun as far over 1 s, by construction.

## Repair of the reading

The first reading weighed the rewards by a factor fitted on each export; with the trigger held it fell to −0.02 to 0.13 and the hits hardly
counted. It gave A +8.6 / −1.1, B +18.9 / −2.2: « undecided » by the rule. The factor saved with each checkpoint replaces it; thresholds unchanged.
C and F were played after the repair. The two earlier notes of the day are read again with it.

## Controls

- Advantage + critic value = scale × the duel's own discounted reward, to 1e-14.
- A reward of known size paid on draw × side: strength read 50.8 / 43.5 / 52.9 / 67.9, by hand 50.7 / 44.5 / 52.9 / 68.7 (A twice, B, 012).
- Null control, the critic's value before the draw acts in place of the advantage: A +3.0, B +4.2, C +1.4, F +0.3.
- Standard error by redrawing whole duels: 2.1–2.2 for A, 3.1 for F.

## Limits

- One seed, two saves, a frozen agent: the credit appears; that a training learns the turn, or that the panorama does, is not shown.
- A passes told by 1.0, half a standard error; F and C, on fresh duels, do not rest on it.
- C was played with the trigger held only: the wide noise in the duel as trained is not measured.
- The credit counts each draw once, given the previous one. Scored as independent at each decision, as `533`–`537` were, it does not hold.
- The network answers the noise: at the learned spread its mean command undoes −0.5 to −1.0 of a held draw within 1 s (64 duels, lead).
- B: told without paid. A draw of 1 sd swings past the target; not looked into.

`ev=8d785e5e on=observation,network,loss,reward,spawn,distribution` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
