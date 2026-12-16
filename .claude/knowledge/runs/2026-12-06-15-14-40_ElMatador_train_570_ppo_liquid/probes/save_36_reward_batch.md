# Reward-side candidate causes read on 570 save_36 (2026-12-16)

Replicate, on the base's reference checkpoint, of the batch read on 571 save_48 and 574 save_11
([note](../../2026-12-13-21-52-42_ElMatador_train_574_ppo_liquid/probes/limit_dense_credit.md)).
Instrument `.claude/skills/rl-hypothesis/scripts/reward_root_batch.py` (16 s, no launch), export
`outputs/train_570_ppo_liquid/probes/save_36_side500_ep16_allframes` (sampled policy, side 500,
16 episodes, 289 487 decisions, $\gamma$ 0.998, $\lambda$ 0.95). Credit = slope of the gesture's
noise on the critic-free $\lambda$-return, in standard errors. Scope: recorded policy, not
retrained; nearest-enemy angles one frame late (≈ 1° on a moving gun); the export's reward holds
the aim potential at scale 1 (≈ 0.07 % of the advantage variance).

| gesture (armed) | n | full reward | own shells only | received, death, kill only |
|---|---|---|---|---|
| turn off-field 0–60 / 60–100 / 100–150 m | 6 170 / 21 006 / 17 950 | +1.2 / +0.1 / +1.1 | +0.3 / +0.9 / +1.4 | +1.6 / −0.6 / +0.5 |
| fine lay < 5°, 0–60 / 60–100 / 100–150 m | 3 329 / 5 671 / 2 228 | +1.0 / +0.4 / −0.2 | +0.9 / +0.4 / −0.6 | +0.9 / +0.3 / +0.4 |
| fire, nearest ≥ 20° off | 59 708 | +1.2 | −0.3 | +2.0 |
| fire, nearest < 2° and < 100 m | 5 299 | +3.1 | +2.9 | +2.5 |

- Return variance: full 4.092, own shells 1.494, the rest 1.022 (share 0.25).
- Shells held at death: mean 0.23, none with 3 or more (271 deaths); remaining life at armed
  decisions: median 57.3 s, first quartile 18.4 s.
- Armed gun within 5° of the nearest by its speed (< 0.5 / 0.5–3 / ≥ 3 m/s): 0.26 / 0.28 / 0.28
  under 60 m, 0.13 / 0.16 / 0.19 at 60–100 m, 0.09 / 0.09 / 0.08 at 100–150 m.

Reading, same as on 571 and 574: the reward credits the aligned shot alone; a shot fired 20° or
more off the nearest enemy is not charged; neither the turn toward an off-field enemy nor the
fine lay is credited, with or without the events of the other tanks; a kept shell does not die
with its tank.
