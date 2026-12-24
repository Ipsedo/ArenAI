# Plan — the formulation: a training problem whose best behaviour is the one judged in game

## Goal

The training problem is stated whole by the developer, derived from the objective in the game. Under it the
behaviour the developer wants in a match earns more than the one they reject, measured before any training. A run
trained under it is judged by a game match and by the developer playing — or a recorded decision to leave it.

## The formulation at HEAD

Training code = run 588's (`d7bac787`) plus the exact shot pairing (`742a9431`) and the per-tank reserve options at
10 / 10. Reward per decision of a living tank (`JoltEnemyTank::get_reward` in `arenai_model`, scales and shaping in
`arenai_agent/src/core/train_environment.cpp`):

$$r_t = 3\sum_{k \in T_t}\delta_k + K_t - \sum_{k \in R_t}\delta_k - M_t + c\,(\gamma\Phi_{t+1}(1 - \text{end}_t) - \Phi_t)$$

$T_t$ the tank's shells landing on an enemy at $t$, $R_t$ the shells it receives, $\delta_k$ the health fraction shell
$k$ removes, $K_t$ = 1 on a kill, $M_t$ = 1 on its death, $\Phi = -\varepsilon/\pi$ the aim potential ($\varepsilon$ the
gun axis off the launch direction to the nearest living enemy), $c$ = 1, $\gamma$ = 0.998, λ 0.95 for actor and critic,
$\text{end}_t$ = death or the all-dry cut.

| piece | training | game |
|---|---|---|
| shells | 10 at start, +2 per hit, 30 at most, no refill; no term of the reward on a shell | same economy |
| fire button | one draw per decision, born at 0.5, sampled | fires when its probability is above 0.5 |
| tanks | 32 | 16, idle player tank |
| arena side | drawn in 500–1000 m per episode, no curriculum | 1000 and 500 in matches |
| guns at the first observation | laid on the nearest reachable enemy, yaw offset 0.1°–180° log-uniform (`reset_laid`) | north-facing |
| end | all dead, all dry (no living tank can still hit), or 180 s | 300 s |

No change since run 570 is validated by a game match: the aim potential, the all-dry cut, the sides without
curriculum, the born-laid spawn. 570 save_36 is the one labelled reference (2026-12-07, « il l'utilise mais que de
près »), living tanks dry at 10 s 0.12 / 0.17 (sides 1000 / 500); 588 saves 5 / 8 / 11: 1.00 / 1.00.

## What is measured about it

Archive: `K588` = `.claude/knowledge/runs/2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/`, `K589` =
`.claude/knowledge/runs/2026-12-22-12-07-01_ElMatador_train_589_ppo_liquid/`, `K571` =
`.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/`, `K580` =
`.claude/knowledge/runs/2026-12-17-10-49-30_ElMatador_train_580_ppo_liquid/`, `KT` =
`.claude/knowledge/comparisons/2026-12-23_ideas-trigger.md`.

On HEAD's formulation, 588 save_5 (135 k), sides 550 / 1000, train rules:

- A shell has no price. Firing minus holding, discounted reward to the episode end: +0.623 ± 0.064 / +0.211 ± 0.036
  under 5° of an enemy, +0.034 ± 0.032 / +0.010 ± 0.020 at 20° or more; the critic's price of one shell
  −0.0001 ± 0.0016 (`K589/probes/save_3_fire_vs_hold.md`).
- Nothing is left to buy with a kept shell: 0.968 / 0.883 of a tank's own hit and kill pay arrives before its first
  dry decision, the episode ends 0.0 / 0.1 s after the last armed living tank, training episodes last 10 s (`KT`).
- The cut pays 0.477 / 0.481 per living tank, 0.35 / 0.78 of all collected reward (`K589/probes/save_3_fire_vs_hold.md`).
- An unselective hold earns less: a tank's own pay falls with the share of its shells it keeps, slope −0.59 ± 0.11,
  side 550 (`K588/probes/save_5_fire_draw_held.md`).
- A cost per missed shell moves the trigger's level at every angle alike (`K588/probes/miss_cost_removal.md`).

By construction, any world: a hit pays 0.44–0.48 and no term charges a shell, so the reward pays a shot from
0.09–0.17 hit per shell; the reserve holds from 0.5 (2 shells back per hit). Measured on 571 save_48
(`K571/matches/save_48_dump_root_cause.md`); the reward and economy code is unchanged since.

Across runs, living tanks dry at 10 s in game (sides 1000 / 500): 570 save_9 0.20 / 0.37 · 580 save_5 0.72 / 0.65 ·
582 save_5 1.00 / 1.00 · 588 save_5 1.00 / 1.00. 580 → 582 changes the world only (curriculum removed, sides
500–1000) and is the one pair that isolates the step to 1.00. 570 → 580 is attributed to none of the aim potential,
the liquid-state restart or the episode end (`K580/probes/trigger_level_cause.md`).

Never measured:

- what a tank with an imposed selective trigger earns in HEAD's world, under the training's reward and by the
  game's count; in the curriculum's world, 571 save_48, an episode end since replaced: less discounted return
  when every tank was gated at 5° and 100 m (−0.9 to −2.8 se), more hits (+1.19, +2.9 se) and return (+0.24,
  +1.6 se) for the gated half of the same episodes at 10°, side 687 (`K571/matches/save_48_dump_root_cause.md`);
- the price of a kept shell on 588 by the return actually played;
- why the trigger turned selective in 570 and 580 between 0.2 and 0.6 M;
- the aim potential alone in a game match; HEAD's reward in the curriculum's world with the born-laid spawn.

## Decided

- The game-symptoms plan is dropped; the problem is in the formulation and this plan is to remedy it (2026-12-24,
  « on suit plus le plan il est biaisé », « il y a un problème dans la formulation »).
- Scope of the restatement (formulation gate, 2026-12-24): the whole training formulation, within the developer's
  principles, verbatim: « tout sauf mes principes : que du rl, pas de magie noire avec du supervisé, que de la
  vision et proprioception en guise d'observation. En gros les memes input et action que le joueur si possible. Le
  jeu doit ne pas bouger de tel qu'il est ». The game column of the table above is fixed; so are the observation
  and the action space.
- The objective in the game (formulation gate, 2026-12-24, options drawn from the developer's recorded words). A
  tank must: aim and hit, even from far (« vise et touche de loin ») · save its shells (« économiser ses obus ») ·
  turn toward the near enemy · not end without shells. A tank is ranked at the end of a match on the damage it
  dealt minus the damage it received; the weights of that count were not asked.
- Standing refusals of principle (`docs/decisions.md`), binding on the restatement unless the developer re-opens
  one: a training-only signal in `arenai_model` (2026-08-17) · a long fire cooldown (10-25) · on-screen information
  duplicated in the proprioception (11-03) · shell regeneration (11-06) · a reward changed for one agent, a
  non-potential aim reward (11-11) · training under assisted or oracle aim (11-16) · privileged critic inputs
  (11-18) · a hard σ floor or a faster entropy regulator (11-22) · a separate aim credit on a potential, an aim
  gradient through Q or latent dynamics (11-24) · supervised target range (11-28) · panorama mask supervision
  (12-01) · any network change (12-13) · supervision of any kind (12-16) · a learning signal of its own for one head
  or a subset of heads (12-23).
- A price on a shell is re-opened (row 2026-12-23).
- Refuted or dropped, not offered again: death at an empty reserve (run 585), 3 shells per hit (586), the distance
  potential (583), a cost on the missed shell and a muzzle-judged shot (removal tests), one hidden fire draw per
  tank (588 save_5), fire button born at 0.1 with starting reserves 1–19 (589).

## Open

| piece | gate | options |
|---|---|---|
| the standing refusals | — | none re-opened · the ones the developer names |
| the restatement | formulation, one question per piece | the developer's own · a round of agent `idea-scout` on their request · leave |
| F0 | launch | run · skip |

## Steps left

1. **→** The training formulation at HEAD against the objective, shown in the chat piece by piece (reward, training
   world, training spawn, episode end, credit horizon, the fire button's birth, each gap between the training and
   game columns): what each piece pays, what it charges, what it leaves free, with its measured figure or « never
   measured ». F0 through the launch gate, note in `K588/probes/`: probe and match with `--fire_under 5`
   (`docs/USAGE.md`), read by `.claude/skills/rl-hypothesis/scripts/gated_vs_free.py`. Under the gate a probe
   episode runs to the 180 s limit.
2. The developer states the restatement whole; agent `archivist` on each piece; the formulation gate per piece;
   one row per decision in `docs/decisions.md`.
3. F1 on the stated restatement, before training code wherever it replays on recorded exports
   (`.claude/skills/rl-hypothesis/scripts/`).
4. Code (skill `design-gate` where a shared surface moves), tests, `final-check`, smoke run in the scratchpad;
   `docs/ARCHITECTURE.md`, `docs/USAGE.md` in the same commit.
5. The training gate; the developer launches. F2, game match, the developer plays, label in
   `.claude/knowledge/game_labels.md`.

## Tests

Written before any code; launches through the launch gate.

- **Known answer of an instrument**, before any reading, stop if not met: a quantity rebuilt from an export equals
  the exported one; shuffled labels read zero within the stated se.
- **F0 — does the problem as posed ask for what the game asks.** 588 save_5 and its last save, HEAD's world, sides
  550 and 1000, half the tanks under an imposed trigger (fire only with the gun under 5° of an enemy, the aim left
  to the policy), the other half free, in the same episodes. Read beyond 2 se, gated against free: the return at
  γ 0.998 (the training's count) and hits and kills per match (the game's count); then the same split under game
  rules. Gated earn more return: the problem asks for restraint and the failure is in learning. Gated score more
  hits and kills and earn no more return: the reward ranks the emptied reserve first. Gated earn no more on either
  count: in this world a kept shell buys nothing, the world is the piece. Scope: a policy never trained under the
  gate.
- **F1 — replay of the stated restatement** on the 588 exports, both spawns, sides 550 and 1000, at its limit value
  then at its proposed value: firing minus holding 20° or more off turns negative beyond 2 se and stays positive
  beyond 2 se under 5° (the method of `K589/probes/save_3_fire_vs_hold.md`). A piece that changes the world or the
  episode end does not replay: it is read on an export played under it. A passed replay did not predict learning on
  run 577.
- **F2 — training**, rule through the training gate, against 588 at equal index. Probe at saves 3 to 5: armed fire
  probability 20° or more off under 0.5 (588: 0.77–0.86). Game match at save_5 against 588 save_5, sides
  1000 / 500, 8 matches, beyond the match-to-match sd of both: living tanks dry at 10 s under 1.00, tanks without a
  hit not above 0.98 / 0.88.
- **Label check**: every game reading ranks the labelled checkpoints as the developer did.
