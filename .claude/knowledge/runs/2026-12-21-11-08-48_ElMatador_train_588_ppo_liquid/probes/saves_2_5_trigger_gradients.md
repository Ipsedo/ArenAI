# train_588 saves 2 and 5 — which term of the objective moves the fire logit, on the axis and off it

Run 588 (`d7bac787`), save_2 (54 k) and save_5 (135 k), read 2026-12-23 09:20.
`arenai_agent_trigger_gradients` built at `d7bac787` (the run's config has `shells`), `--spawn_side 1000
--scope actor --cuda`, `--nb_episodes 100` (save_2, 18 rollouts, 28 min) and `48` (save_5, 11 rollouts, 16 min):
`outputs/train_588_ppo_liquid/probes/save_2_side1000_trigger_gradients_actor_100ep.json`,
`save_5_side1000_trigger_gradients_actor_48ep.json`, read with `rl-hypothesis/scripts/read_term_gradients.py`.
The probe plays the game's spawn (guns north), sampled policy, 32 tanks, 10 shells; episodes last 5–10 s, so 4
episodes are one rollout (a first launch at 4 episodes had no se and was discarded).

Move = Adam-preconditioned ascent direction of a term, projected on the gradient of a mean fire logit, per
rollout of 300 steps × 32 tanks; ± = se over rollouts. On axis = armed rows with the best target under 5°
(13 609 / 7 158 rows); off axis far = 5° or more, target at 200 m or more (23 543 / 10 207 rows).

Decision rule written before the launch: a term lifts the off-axis logit beyond 2 se and by the on-axis amount
⟹ that term is the lift; no term beyond 2 se ⟹ undecided, no extension.

## Verdict

Undecided on the lift: no policy-gradient term moves the off-axis fire logit beyond 2 se at either save.
Established beside it:

- The fire logit moves as one block. Per term, the off-axis move against the on-axis move over the rollouts:
  correlation 0.988–0.999, slope 0.92–1.02; the fire term's on-axis move minus its off-axis move is −0.2 ± 2.2
  (save_2) and −32 ± 22 (save_5) against a spread per rollout of 195 and 585.
- The other heads' terms carry the fire logit's moves. Share of the rollout-to-rollout variance of the off-axis
  move: canon 0.65 / 0.64, drive 0.27 / 0.30, fire 0.08 / 0.03, zoom 0.01 / 0.02.
- Every entropy bonus lowers the fire logit, 0 positive rollouts of 18 and 11: summed −43.8 ± 0.4 and −177.8 ± 2.6.

## Move of the off-axis far fire logit, per term

| term | save_2 (18 rollouts) | save_5 (11 rollouts) |
|---|---|---|
| canon policy gradient | +207 ± 137 (12/18 positive) | −693 ± 765 (5/11) |
| drive policy gradient | +66 ± 89 (9/18) | −751 ± 526 (4/11) |
| fire policy gradient | −34 ± 47 (8/18) | +138 ± 167 (7/11) |
| — fire, on axis, target < 100 / 100–200 / ≥ 200 m | +0.5 ± 1.5 / +3.7 ± 15 / −22.5 ± 34 | +15 ± 12 / −28 ± 93 / −24 ± 169 |
| — fire, off axis, 100–200 / ≥ 200 m | +10 ± 22 / −25 ± 23 | +85 ± 76 / +84 ± 110 |
| zoom policy gradient | +21 ± 14 (12/18) | +11 ± 138 (5/11) |
| entropy bonuses, all heads | −43.8 ± 0.4 (0/18) | −177.8 ± 2.6 (0/11) |
| the eight terms summed | +217 ± 179 (10/18) | −1472 ± 611 (2/11) |

The on-axis logit reads the same within the slopes above (summed +239 ± 183 and −1658 ± 617). One cell of the
canon split passes 2 se, downward (nearest enemy at 200 m or more, save_5, −437 ± 194), among some forty cells.

## Scope

One update direction at each save's weights under the game's spawn at side 1000; the angle is split at 5° only;
11 rollouts at save_5 where 16 were planned (episodes shorter than the timed slice). With
`probes/fire_push_by_source.md` (on the axis the decisions carry a push paid by the hits, off the axis none):
whatever lifts the fire logit lifts it at every angle alike. Not measured: which parameters carry the common
move (`--scope cell` against `actor`, the fire head's bias), and the same reading under the training's spawn.
