# Idle duel: why the trigger does not wait

2026-12-27, `outputs/idle_duel_005`–`007_ppo_liquid` (shortened future, angle given as numbers), save_1 (10 k) and save_10
(100 k). 1536 duels per save, half born at any angle as in training, half 30° or more off; sampled play.

## Verdict

**Firing off target costs, and the learner sees it. The shots on target raise the trigger at every angle, about three times
harder than the shots off target lower theirs, through the fire head.** Rule written before the run: cost real (2 standard
errors), seen by the learner's advantage, on-axis push larger.

This is a step at two saves, not the cause: `idle_duel_001` has the same spill at 10 k and learns to wait. The cause is
the rarity of the off-target decisions (`2026-12-28_trigger-cause-retested.md`).

| gun over 18° off | save_1 | save_10 |
|---|---|---|
| probability to fire when armed | 0.66 | 0.86 |
| decisions with that probability under 0.5 | 0 | 0 |
| real cost of firing instead of holding, share of the duel's value | −16 ± 2 % | −10.4 ± 1.6 % |
| same, by the learner's advantage | −9 ± 1 % | −8.1 ± 1.0 % |
| share of the armed decisions in training | 0.09 | 0.08 |

Under 3°: probability 0.70 / 0.94, firing earns +2.8 ± 1.0 % / +1.3 ± 1.1 %.

Move of the trigger's logit at 18–60° (×1000 per unit of plain gradient, 12 rollouts, ± one standard error):

| whose decisions push | save_1 | save_10 |
|---|---|---|
| 6° or less | +310 ± 25 | +153 ± 36 |
| 6–18° | −87 ± 16 | −33 ± 15 |
| over 18° | −25 ± 8 | −49 ± 17 |
| turret and drive | +40 ± 29 | −1054 ± 967 |
| entropy bonus, at its coefficient (1e-3 / 2.7e-4) | −3 | −1 |

- A push from under 3° moves the logit at 18–60° by 0.68 / 0.74 of what it moves its own. With the step scaled as Adam does:
  same signs, same order.
- 0.90–0.92 of that push goes through the weights of the fire head (one linear layer on the cell's output), 0.05–0.09
  through the cell, 0.01–0.03 through the head's bias (4 rollouts). Same block move as run 588 in the game
  (`fire_logit_parts.md`).
- The logit at 18–60° falls behind the one under 3° as training goes on, more than half of it because the off-target decisions
  come early in the duel (gap 0.9 raw, 0.4 at the same moment, save_10). It stays above 0, and the deterministic agent
  fires as soon as it is.
- The real cost at 18–60° (−10.7 ± 1.8 %) is the one the idealised duel gave (−10.5 %).

## Not established

- The push is read at two saves, one step at a time. That it alone made the climb from 0.5, and that the trigger
  would wait without the shared part, needs a training.
- Turret and drive: in the real update, clipped, within noise (−0.1 ± 1.0 ×1000 per update at save_10).
- The runs under the game's reward (002–004) were not read this way.

## Known answers

- The sum of the pushes gives the logit's move after a real small step: 1950 against 1943 (save_10, under 3°).
- Shots redrawn at random: cost over 18° −1.4 ± 2.2 % / −1.0 ± 1.6 %; a cost of −10 % imposed on them reads −5.6 / −11.4 %.
- A decision in cooldown gives the trigger no gradient (code: masked log-probability and entropy).

`ev=1d0b6ec1 on=reward,network,probe` — disposable copy of `idle_duel.cpp`, not in the repo.
