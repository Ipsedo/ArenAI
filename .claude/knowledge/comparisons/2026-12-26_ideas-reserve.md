# Idea round on the emptied reserve, the formulation in question (2026-12-26)

Step 1 of `.claude/plans/2026-12-25_one-solution-per-game-problem.md`, on the developer's request (« il faut remettre en
question ma formulation du problème »). Agent `idea-scout`, blind to the current form; agent `archivist` on each; readings
on exports already on disk, 588 save_5 at the training's spawn, side 550, unless said. Nothing trained.

## Verdict

Three designs, none trained. The first is refused by the developer: a draw kept for the match ties a tank's
fire decisions together, the played actions no longer follow the per-decision Bernoulli PPO differentiates, and the policy
gradient is biased; its probe was unfavourable, not decided. The other two are unread by their own test.

| candidate | what it is | archive | readings |
|---|---|---|---|
| the fire draw tied to the sight | sampling only: alike sights get the same fire draw for the whole match | never tried; one draw per tank per match refuted | probed at saves 1 and 5: unfavourable, not decided (`../runs/2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/probes/sight_draw.md`) |
| the near enemy, the gun turned elsewhere | 16 pairs, side 500–1000 m, pair distance log-uniform from 15 m to a quarter of the side, gun bearing uniform, fixed from the first step | close: range duels of 2026-12-19 dropped before training (0.005–0.007 hit per shell untrained), sides mixed from the start slower (566); against rows 2026-12-25 (born laid kept) and 2026-12-01 (spaced spawn) of `docs/decisions.md`, the developer's to re-open | hit per shell gained by waiting 1 s, gun 20° or more off, enemy at 30–60 m: 588 save_5 −0.001 (laid) / +0.028 (north), 590 saves 8 / 11 north +0.108 / +0.147, 591 saves 5 / 8 / 11 +0.133 / +0.216 / +0.212; 590 empties its reserve all the same: nearness alone is not enough |
| rival lineages | four networks in shared matches, the lowest on damage dealt less received replaced by a noisy copy of the best | never tried; `arenai_agent_match` loads one checkpoint | tanks firing only under 5°, dealt less received: +0.293 ± 0.084 (550) / +0.038 ± 0.062 (1000) at save_5, +0.339 ± 0.079 / +0.133 ± 0.072 at save_20; about 4 times the play |

Closed by the scout: a price on a shell alone. A tank firing only under 5° withholds 281 pulls per match on average for
+0.54 of return, 0.002 per pull against a return spread of 2 to 3.
