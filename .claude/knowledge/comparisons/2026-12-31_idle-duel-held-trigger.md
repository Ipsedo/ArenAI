# Idle duel with images: the emptied reserve is not what takes the credit of the turn away

2026-12-31, `idle_duel_016` (births drawn over the map), save_2 and save_5 (20 k and 50 k index), 640 duels each born over 90° off, sampled
play, no training. The trigger is held until the gun has been within 18° of the target; the rest is the agent's: a diagnostic, not a
remedy. Rule written before the launch: `outputs/idle_duel_held_trigger_2026-12-31/rule.md`, raw data beside it.

## Verdict

**With all its shells kept and seven times longer to turn, a turret move toward the target behind is still worth nothing: signal +1.8 ± 2.0
in the learner's advantage, −0.9 ± 2.0 in what the duel pays. The lead of `2026-12-31_idle-duel-panorama-signal.md` (reserve emptied before
the gun arrives) is refuted. By the rule: next, how the turn is tried, one decision of noise being too little (formulation gate).**

## Signal

Strength (× 1000): over decisions 90–170° off, sum of advantage × turret noise × side of the target, over its own noise, divided by the
square root of the live decisions. Comparable between duels of different lengths. Told: the learner's advantage; paid: with λ = 1.

| | told | paid | gun arrived | duels that pay | decisions | shells before arrival |
|---|---|---|---|---|---|---|
| 016 save_2 and save_5, trigger free | +7.1 ± 4.5 | +2.7 ± 4.5 | 0.06 / 0.16 | 0.03 / 0.11 | 25 / 27 | about 9 |
| **016 save_2 and save_5, trigger held** | **+1.8 ± 2.0** | **−0.9 ± 2.0** | 0.59 / 0.55 | 0.43 / 0.46 | 190 / 186 | 0 |
| 012 save_1 / save_2, angle as numbers | +37.1 / +26.9 | +14.9 / +15.9 | 0.52 / 0.81 | 0.19 / 0.61 | 33 / 46 | |

| rule, in this order | read | |
|---|---|---|
| gun arrived under 0.40, or random side beyond 2.5 se: test at fault | 0.57; +2.3 ± 2.0 | no |
| told ≥ 15 and paid ≥ 8: the emptied reserve takes the credit away | +1.8, −0.9 | no |
| told + 2 se < 15 and paid + 2 se < 8: it does not; how the turn is tried | +5.8, +3.1 | **yes** |

Trigger held, by save: told −1.0 / +4.4, paid −2.5 / +0.5, ± 2.9.

## Controls

- A credit of strength 20 added to the advantage raises the reading by 20.0 on both saves.
- 012, which learns the turn, is read at +27 to +37.
- A slice of 128 duels before the launch gave +14.5 ± 6.6; not counted, not confirmed.

## Limits

- One seed. The critic was trained with the trigger free; « paid » uses it as a baseline only.
- What the whole turn pays at save_2 and save_5 was not measured; at save_10 of `014` / `015` it pays +0.100 ± 0.012 and a small shift
  nothing (`2026-12-30_idle-duel-turn-pay.md`), the same shape.

`ev=8d785e5e on=observation,network,loss,reward,spawn` — disposable copy of `idle_duel.cpp` and scripts, not in the repo.
