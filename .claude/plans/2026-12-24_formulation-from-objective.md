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

Archive, under `.claude/knowledge/`: `K570` = `runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`, `K571` =
`runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/`, `K580` =
`runs/2026-12-17-10-49-30_ElMatador_train_580_ppo_liquid/`, `K588` =
`runs/2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/`, `K589` =
`runs/2026-12-22-12-07-01_ElMatador_train_589_ppo_liquid/`, `K590` =
`runs/2026-12-24-11-18-24_ElMatador_train_590_ppo_liquid/`, `KT` = `comparisons/2026-12-23_ideas-trigger.md`, `KF` =
`comparisons/2026-12-24_ideas-formulation.md`.

### Where the emptied reserve comes from

Living tanks dry at 10 s in a game match, sides 1000 / 500, 8 matches, one seed per run (`K570/matches/`,
`K580/matches/`, `K588/matches/`):

| run | training world | 135 k | 189 k | 243–297 k | 513 k | later |
|---|---|---|---|---|---|---|
| 570 | curriculum (mean side 290–480 m), guns north | 0.61 / 0.61 | 0.39 / 0.48 | 0.20 / 0.37 (243 k) | 0.24 / 0.31 | 0.12 / 0.17 (985 k) |
| 579 = 570 + potential in the reward + liquid-state restart | same | 0.78 / 0.79 | 0.30 / 0.47 | ends at 200 k | | |
| 580 = 579 + the all-dry end's wait cut short (`66e9a1a0`) | same | 0.72 / 0.65 | 0.56 / 0.63 | 0.53 / 0.58 (297 k) | 0.40 / 0.42 | 0.26 / 0.30 (702 k) |
| 582 = 580 − curriculum | sides 500–1000 m, guns north | 1.00 / 1.00 | ends at 136 k, training hit 0.007 | | | |
| 588 = 582 + born-laid guns | sides 500–1000 m, guns born laid | 1.00 / 1.00 | 1.00 / 1.00 (216 k) | 1.00 / 1.00 (297 k) | | free half 1.00 / 1.00 (540 k, F0) |
| 590 = 588 in small sides | sides 250–445 m, guns born laid | 1.00 / 0.99 | 1.00 / 0.99 (216 k) | 1.00 / 0.99 (297 k) | | |

- Every run empties its reserve at 135 k. The curriculum runs then learn to keep it; 580 does so under HEAD's
  reward and episode end, later than 570: no lasting gap between 570 and 580 on the reserve. What lasts between
  them is the one-way fast turret sweep, in 579 from 135 k (`K570/matches/save_5_save_7.md`,
  `K580/matches/save_19_save_26.md`).
- 580 → 588 nets two differences (`git diff 66e9a1a0 d7bac787`; reward, episode end, network, observation and
  action equal): the spawn side law (`965f9d26`, `68a4918a`) and the born-laid guns (`68a4918a`). Each is isolated
  at 135 k only, where every run empties, and 582 never learned to hit.
- Run 590, 588's training in sides of 250–445 m, never leaves 588's level (`K590/matches/`). Its test is void
  under the guard (Decided): 0.09 / 0.12 / 0.13 hit per shell in a match at side 500 at saves 5 / 8 / 11, and it
  names neither the sides nor the born-laid guns. In training it hits as 580 does (0.37 against 0.38 per shell at
  270–300 k) and its episodes do not lengthen (`ep` 13.9 s against 26.7 s).
- The guard and the reserve reading move together in every run played: hit per shell in a match at side 500
  0.08–0.13 where every living tank is dry at 10 s (588, 590), 0.19–0.25 where 0.37–0.65 are (570, 580). A run
  that empties its reserve does not meet the guard.
- 582's code (`952d78a9`) starts guns north and takes `--min_spawn_side` / `--max_spawn_side`; its settings equal
  590's but for the born-laid guns. Its training binary: `cmake-build-582/` (untracked), run with
  `LD_LIBRARY_PATH=cmake-build-582`.
- Training columns at 135 k → 300 k: `dry` does not separate 580 from 588 (0.61 → 0.59 against 0.60 → 0.58); the
  episode length `ep` does (17 → 27 s against 10 → 10 s), flat in 580 before 135 k. Run 584 had `ep` 9 s at 135 k
  and 0.64 / 0.77 in game at 162 k.
- The all-dry end and its value cut to 0 exist since `4ef77141` (2026-12-01), 570 included; `66e9a1a0` shortens
  the wait after the last armed tank (13–20 s on 579 save_5, 0.2–3.3 s on 580 save_7, 0.0 / 0.1 s on 588 save_5).
  579 against 580 is its one isolating training: cut or seed undecided at 189 k
  (`K580/probes/trigger_level_cause.md`), and 580 keeps its reserve by 702 k.

### On HEAD's formulation, 588 save_5 (135 k), sides 550 / 1000, train rules

- A shell has no price. Firing minus holding, discounted reward to the episode end: +0.623 ± 0.064 / +0.211 ± 0.036
  under 5° of an enemy, +0.034 ± 0.032 / +0.010 ± 0.020 at 20° or more; the critic's price of one shell
  −0.0001 ± 0.0016 (`K589/probes/save_3_fire_vs_hold.md`).
- Nothing is left to buy with a kept shell: 0.968 / 0.883 of a tank's own hit and kill pay arrives before its first
  dry decision, the episode ends 0.0 / 0.1 s after the last armed living tank, training episodes last 10 s (`KT`).
- The cut pays 0.477 / 0.481 per living tank, 0.35 / 0.78 of all collected reward (`K589/probes/save_3_fire_vs_hold.md`).
- An unselective hold earns less: a tank's own pay falls with the share of its shells it keeps, slope −0.59 ± 0.11,
  side 550 (`K588/probes/save_5_fire_draw_held.md`).
- A cost per missed shell moves the trigger's level at every angle alike (`K588/probes/miss_cost_removal.md`).
- F0 (`K588/probes/f0_gated_half.md`), saves 5 and 20, a random half of each episode's tanks firing only under 5°
  of an enemy: under train rules the gated half earns more return at γ 0.998 than the free half (+0.25 to +0.75,
  2.1 to 4.1 se), more hits and kills, with as many shells at save_5; no less of its own pay before 10 s, alone to
  collect afterwards. Under game rules more hits at side 500 (2.4 and 4.3 se), under 2 se at side 1000. In the
  same episodes one shot at 20° or more still reads as a held shell and the critic prices a shell at 0. Scope: half
  gated, episodes of 81 – 180 s against 10 s ungated, a policy never trained under the gate.
- One measurement per design of the idea round (`KF`), none on a policy retrained under it. Break-even world: the
  critic prices a shell at 0 where a shell pays for itself, an instrument that also reads 0 where restraint earns.
  Lay earned: an untrained network with guns north scores no hit in 1 024 tank-episodes at 2 tanks, 0.003–0.035
  per tank-episode at 4–16 (side 550), under the 32-tank level that did not start in 582; sides under 550 m not
  read. Shell at half a hit: F0's gated half keeps its lead under it (+0.54 ± 0.07 / +0.11 ± 0.05 at save_5) and
  its own shooting nets a loss in the four cells (0.22–0.38 hit per shell): never firing earns more than firing
  under 5°. Pay booked to the shot: the credit window keeps the laid shot's signal beyond 250 m at side 550 (0.150
  against 0.154), undecided at side 1000. The base of the four (unweighted events, no aim potential): the gated
  half's lead holds at side 550 (2.9 and 3.1 se) and is under 2 se at side 1000.

By construction, any world: a hit pays 0.44–0.48 and no term charges a shell, so the reward pays a shot from
0.09–0.17 hit per shell; the reserve holds from 0.5 (2 shells back per hit). Measured on 571 save_48
(`K571/matches/save_48_dump_root_cause.md`); the reward and economy code is unchanged since.

Never measured:

- what, in the curriculum's world, teaches 570, 579 and 580 to keep their reserve after 135 k;
- 582 past 136 k; 587 in a game match (saves to 351 k on disk); 588 ungated past 297 k (saves 12–20 on disk); a
  second seed of any run;
- what one tank with an imposed selective trigger earns among 31 free ones, the case of a tank that deviates
  alone during training (needs a share other than one half in `--fire_under`);
- the price of a kept shell on 588 by the return actually played;
- the aim potential alone in a game match.

## Decided

- The game-symptoms plan is dropped; the problem is in the formulation and this plan is to remedy it (2026-12-24,
  « on suit plus le plan il est biaisé », « il y a un problème dans la formulation »).
- The cause of the emptied reserve is searched before the restatement (2026-12-24, « Reprends la cause »).
- A reserve reading counts only if the run hits in a match as 580 does, 0.19–0.25 hit per shell at side 500
  (training gate, 2026-12-25, « Touche en match, tel qu'écrit », against the training column).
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
  or a subset of heads (12-23). None covers the curriculum or the spawn.
- A price on a shell is re-opened (row 2026-12-23).
- Refuted or dropped, not offered again: death at an empty reserve (run 585), 3 shells per hit (586), the distance
  potential (583), a cost on the missed shell and a muzzle-judged shot (removal tests), one hidden fire draw per
  tank (588 save_5), fire button born at 0.1 with starting reserves 1–19 (589).

## Open

| piece | gate | options |
|---|---|---|
| the standing refusals | — | none re-opened · the ones the developer names |
| the control training | training | 582's code with sides drawn in 250–445 m, the born-laid guns the one variable against 590, rule of test D, stop at save_11 · another control the developer names · none |
| the born-laid guns, if test D names them | formulation (`docs/decisions.md` row 2026-12-21: « keeping or reverting the born-laid spawn open ») | revert · keep · the developer's own |
| the restatement | formulation, one question per piece | the developer's own · one of the four designs of `KF` (break-even world · lay earned · shell at half a hit · pay booked to the shot), each on a base of unweighted events without the aim potential · leave |
| the fire rank read by training | shared surface, boundary of 2026-08-17 | needed by « pay booked to the shot » only |

## Steps left

1. **→** The control training through the training gate; the developer launches, 590 stopped first:
   `LD_LIBRARY_PATH=cmake-build-582 ./cmake-build-582/arenai_agent_train --output_folder outputs/train_591_ppo_liquid
   --resources_folder resources --cuda --min_spawn_side 250 --max_spawn_side 445 ppo_liquid`. Read under test D:
   game match at saves 5, 8 and 11 with a match binary built at `952d78a9` (skill `game-match` § 1, launch gate);
   notes in the run's archive folder (`run_identity.py`), `.claude/knowledge/INDEX.md`.
2. By test D's branch. The born-laid guns ⟹ that piece to the developer. Neither alone or void ⟹ a second seed
   of 580 (training gate; a second seed of 579 / 580 was declined on 2026-12-18). Undecided ⟹ the control
   continued to 513 k (training gate).
3. The developer states the restatement whole — their own, one of the four designs, or leave; none of the four is
   conclusive on its measurement. Agent `archivist` on each piece; the formulation gate per piece; one row per
   decision in `docs/decisions.md`. Never shown for lack of an isolating measurement: the credit horizon, the fire
   button's birth.
4. F1 on the stated restatement, before training code wherever it replays on recorded exports
   (`.claude/skills/rl-hypothesis/scripts/`).
5. Code (skill `design-gate` where a shared surface moves), tests, `final-check`, smoke run in the scratchpad;
   `docs/ARCHITECTURE.md`, `docs/USAGE.md` in the same commit.
6. The training gate; the developer launches. F2, game match, the developer plays, label in
   `.claude/knowledge/game_labels.md`.

## Tests

Written before any code; launches through the launch gate.

- **Known answer of an instrument**, before any reading, stop if not met: a quantity rebuilt from an export equals
  the exported one; shuffled labels read zero within the stated se.
- **D — control run**, 582's code in sides of 250–445 m, game match at saves 5, 8 and 11 (135, 216, 297 k), sides
  1000 / 500, 8 matches, against 590 at the same saves (1.00 / 0.99) and 580 (0.72 / 0.65 at 135 k, 0.53 / 0.58
  at 297 k). Living tanks dry at 10 s under 0.80 by 297 k ⟹ the born-laid guns are the cause; 0.95 or more ⟹
  neither the sides nor the guns alone, 580's own result is to repeat; between ⟹ undecided. Valid only if the
  control hits in a match as 580 does (0.19–0.25 hit per shell at side 500): a control that empties its reserve
  is void as 590 is, one that keeps it stands beside a void 590.
- **F1 — replay of the stated restatement** on the 588 exports, both spawns, sides 550 and 1000, at its limit value
  then at its proposed value: firing minus holding 20° or more off turns negative beyond 2 se and stays positive
  beyond 2 se under 5° (the method of `K589/probes/save_3_fire_vs_hold.md`). A piece that changes the world or the
  episode end does not replay: it is read on an export played under it. A passed replay did not predict learning on
  run 577, and in F0's episodes this reading stays within 2 se of 0 at 20° or more while the imposed trigger earns
  +0.25 to +0.75 of return.
- **F2 — training**, rule through the training gate, against 588 at equal index. Probe at saves 3 to 5: armed fire
  probability 20° or more off under 0.5 (588: 0.77–0.86). Game match at save_5 against 588 save_5, sides
  1000 / 500, 8 matches, beyond the match-to-match sd of both: living tanks dry at 10 s under 1.00, tanks without a
  hit not above 0.98 / 0.88.
- **Label check**: every game reading ranks the labelled checkpoints as the developer did.
