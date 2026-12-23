# Plan — the four game symptoms: a measured cause chain, then a correction the developer states

## Goal

Each of the four game symptoms has a cause chain ended on a piece of the code or of the formulation, a correction
stated by the developer, trained, and judged in a game match and by the developer playing — or a recorded decision to
leave it.

## Where things stand

Training code at HEAD = run 588's (`d7bac787`) plus the exact shot pairing (`742a9431`) and the per-tank reserve
options at 10 / 10. Reward per decision of a living tank (`JoltEnemyTank::get_reward`,
`arenai_agent/src/core/train_environment.cpp`):

$$r_t = 3\sum_{k \in T_t}\delta_k + K_t - \sum_{k \in R_t}\delta_k - M_t + c\,(\gamma\Phi_{t+1}(1 - \text{end}_t) - \Phi_t)$$

$T_t$ the tank's shells landing on an enemy at $t$, $R_t$ the shells it receives, $\delta_k$ the health fraction shell
$k$ removes, $K_t$ = 1 on a kill, $M_t$ = 1 on its death, $\Phi = -\varepsilon/\pi$ the aim potential ($\varepsilon$ the
gun axis off the launch direction to the nearest living enemy), $c$ = 1, $\gamma$ = 0.998, λ 0.95 for actor and critic.
$\text{end}_t$ = death or the all-dry cut (no living tank can still hit): the last step then pays $-\Phi$, +0.41 to
+0.48 per living tank. Shells: 10 at start, +2 per hit, 30 at most, no refill; fire button born at 0.5.

| | training | game match |
|---|---|---|
| tanks | 32 | 16, idle player tank |
| side | drawn in 500–1000 m per episode, no curriculum | 1000 and 500, 8 matches, seeds 0–7 |
| guns at the first observation | laid on the nearest reachable enemy, yaw offset 0.1°–180° log-uniform (`reset_laid`) | north-facing |
| actions | sampled | deterministic |
| end | all dead, all dry, or 180 s | 300 s |

No change since 570 is validated by a game match: the aim potential, the all-dry cut, the game's sides without
curriculum, the born-laid spawn (its probe rule carried, its game rule not; keeping or reverting it is open,
`docs/decisions.md` row 2026-12-21). 570 save_36 (985 k) is the one labelled reference (2026-12-07, « il l'utilise
mais que de près »); 575 save_41 is labelled « désastreux » (2026-12-15); no run 576–589 was played. The game bundles
587 save_3 as a dummy preset.

Archive: `K588` = `.claude/knowledge/runs/2026-12-21-11-08-48_ElMatador_train_588_ppo_liquid/`, `K570` =
`.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`, `KI` =
`.claude/knowledge/comparisons/2026-12-23_ideas-teaching-outside-network.md`. Runs 581–589, one line each:
`.claude/knowledge/INDEX.md`.

## The four symptoms

Game matches of 588 saves 5 / 8 / 11 (135 / 216 / 297 k, `K588/matches/`), sides 1000 / 500; 570 save_36 beside.

| symptom in game | 588 | 570 save_36 | chain | next link |
|---|---|---|---|---|
| S1 hits only close | tanks without a hit 0.98 / 0.83–0.88, hit per shell 0.01 / 0.08–0.11 | 0.82 / 0.34, 0.14 / 0.33 | not measured on 588 | hit per shell by range band, share of shells into the void |
| S2 gun swings near a target | no game reading; probe save_5, sides 550 / 1000: within 1° on 0.16 / 0.10 of decisions at 0.5–2 s | yaw error 1.8–2.1°, flips 0.6 (side 500) | none under this reward and world | `match_gun_reading.py` on 588 |
| S3 no turn toward an out-of-view enemy | no game reading; probe: command toward the enemy 0.49–0.51 (0.5 = chance) | flank target under 60 m, toward / away 0.42 / 0.39 (side 500) | § S3, four links measured | what the turret head's update does off view |
| S4 reserve emptied | living tanks dry at 10 s 1.00 / 1.00 at every save | 0.12 / 0.17 | § S4, measured on 588 | a correction the developer states |

Recorded beside the four: the player never hit (0 impacts; 570 save_36 side 500: 14.1); tanks nearly still, no
approach; a dry tank's gun riding high (588 save_11 8.2° / 5.6°); turret commands in the majority direction
0.59 → 0.69 at side 1000.

## S3 — the turret, on 588 save_5

Replays on the exported policy and critic, sides 550 / 1000. Notes in `K588/probes/`: `save_5_why_no_turn.md`,
`save_5_offview_side_decoding.md`, `save_5_cut_payment.md`, `save_5_turret_signal_apart.md`,
`save_5_reach_start_offset.md`.

- Established: no turn to an enemy starting beyond 30° (20° at side 1000), sampled or deterministic, either spawn.
  Under 100 m the heads' input carries the off-view enemy's side (AUC 0.68 under 60 m, 0.62 at 60–100 m; untrained
  0.48 / 0.52) and the mean turret command does not (0.49 / 0.51). Off view the aim help is the turn's only payer,
  0.03–0.04 of the advantage's variance. Correlation of the turret noise toward the enemy with the advantage
  0.008–0.030 against a ceiling of 0.096–0.233; no part of the advantage removed alone lifts it (0.005–0.034).
- Refuted: the critic absorbing the potential; more training (AUC flat 81 k → 540 k); exploration unable to turn;
  the turn unpaid; the empty reserve hiding the turn; the payment at the cut and the λ 0.95 credit as what holds the
  whole advantage down.
- Undecided: the turret head's gradient step off view. Read once on `save_5_side550_built_64ep_feat` (game's spawn):
  the surrogate's gradient on the turret mean's last layer along a linear reader of the enemy's side, × 1000, +59 ± 71
  in view and −21 ± 53 off view, against +1255 ± 407 and +1341 ± 178 for an advantage that pays the noise; resolving
  the off-view correlation needs about 40 times that export.

## S4 — the trigger, on 588 saves 2 and 5

`K588/probes/fire_push_by_source.md`, `saves_2_5_trigger_gradients.md`, `fire_logit_parts.md`.

- Hits pay the shot with the enemy under 5°: push per armed decision × 1000, +16.9 ± 3.8 / +13.2 ± 5.7 at save_2,
  +8.5 ± 2.3 / +7.5 ± 3.1 at save_5 (training's spawn, sides 550 / 1000). 20° or more off: −0.1 ± 2.7 at save_5.
- The fire head is linear on the cell's output and reads the part of it common to every armed decision: without it
  the off-axis fire probability is 0.43 / 0.48 where the save fires at 0.78.
- A push on the on-axis decisions moves the off-axis logit by 0.83–1.02 of its on-axis move (sides pooled 4.1 se at
  each save; save_2 side 1000 alone 1.8 se). The off-axis decisions' own pushes do not move it. The entropy bonus
  lowers the logit, 400 times weaker.
- Not accounted for: 582 save_5 fires at 0.65–0.67 at every angle with hits at the random floor; 589 climbed from
  0.12 to 0.67 off axis by 81 k. Neither has this reading. Not measured on 588: save_1, the cell against the encoders.

## Decided

- The developer's frames, verbatim: « on cherche une solution sans biais d'aditivité, une correction de l'existant »
  (2026-12-15); « on va repartir sur une base saine : on enlève les pensements et ajouts qui ne règlent pas le problème
  intrasèquement » (2026-12-16); « c'est qu'alors il y a plusieurs problèmes et donc plusieurs corrections / solutions
  à envisager » (2026-12-16); « c'est là que tu dois chercher et mesurer beaucoup plus d'idées » (2026-12-19).
- Standing refusals of principle (`docs/decisions.md`), binding unless the developer re-opens one: a training-only
  signal in `arenai_model` (2026-08-17) · a long fire cooldown (10-25) · on-screen information duplicated in the
  proprioception (11-03) · shell regeneration (11-06) · a fire-rate constraint or a fire cost, fixed or adaptive
  (11-09) · a reward changed for one agent, a non-potential aim reward (11-11) · training under assisted or oracle aim
  (11-16) · privileged critic inputs (11-18) · a hard σ floor or a faster entropy regulator (11-22) · a separate aim
  credit on a potential, an aim gradient through Q or latent dynamics (11-24) · supervised target range (11-28) ·
  panorama mask supervision (12-01) · any network change (12-13) · supervision of any kind (12-16, « ça serait
  tricher ») · a learning signal of its own for one head or a subset of heads (12-23).
- Validated: no refill, no teleport, no empty-reserve penalty under the game shell rule (row 2026-12-01). Movement is
  instrumental, not rewarded (2026-09-09).
- Refuted or dropped, not offered again: death at an empty reserve (run 585), 3 shells per hit (586), the distance
  potential (583), range duels (dropped before training, 12-19), a miss cost and a muzzle-judged shot (removal tests,
  12-13 and 12-16), AR(1) exploration noise (533–538), GAE λ above 0.95 as a turn lever. Fire button born at 0.1 and
  starting reserves 1–19 were trained together (589, stopped at 127 k) and removed as defaults, neither validated.
- The idea round of 2026-12-23 (`KI`): four candidates, none passes.
- No training-seed repeat of 579 / 580 (2026-12-18, « pas de seconde graine on passe à la suite »).

## Open

| piece | gate | options |
|---|---|---|
| S3 — the turret head's update off view | launch, for what the recorded exports cannot decide | step 1 first |
| S4 — the correction | formulation, one question per piece | the developer's own · leave |
| S3 — the correction, once its chain ends | formulation | the developer's own · leave |
| the born-laid spawn | formulation (row 2026-12-21) | keep · revert to north-facing guns |
| run 587 (critic λ 0.995, 371 k) | launch | its rule's probes at saves 5–6 and match at save_6, never run · record as left |
| a label on a 588 save | — | the developer plays one: no labelled checkpoint is among those matched since 580, so no reading can be checked against a verdict |
| game readings never run on 588 | launch | `flank_turn.py`, `match_gun_reading.py`, `void_fire.py` on saves 5 / 8 / 11 · leave |

## Steps left

1. **→** S3, free: the turret head (`mu`, linear on the cell's output, `liquid_actor.cpp`) read as the fire head was
   in `rl-hypothesis/scripts/fire_logit_parts.py` — its exact gradient step under the trainer's advantage, off view
   against in view, by the decisions that push — on the feature exports at the training's spawn,
   `outputs/train_588_ppo_liquid/probes/save_{2,5}_side{550,1000}_laid_drawn_64ep_feat`. Agent `archivist` before; the
   known answers of `save_5_turret_signal_apart.md` first (an advantage paying the noise, shuffled noise); the rule
   written before the reading. On the trigger the game's-spawn exports read noise where these read 4 se.
2. S3: the launch for what step 1 leaves undecided; the chain ended on a piece, or its next link named; note and fact
   line in `K588`.
3. S4, then S3: the developer states the correction; agent `archivist`; its removal test (T1); gates; code, tests,
   `final-check`, smoke run; public docs in the same commit; a training the developer launches.
4. T2 on that training; game match; the developer plays; label in `.claude/knowledge/game_labels.md`.
5. S1, S2: their chains on 588 (hit per shell by range band, yaw error near a target), then as steps 3–4.
6. The born-laid spawn: put to the developer with the 588 readings.

## Tests

Written before any code; launches through the launch gate.

- **Known answer of an instrument**, before any reading, stop if not met: a quantity rebuilt from an export equals
  the exported one (fire probability: 6e-7); an advantage built to pay the gesture passes; shuffled labels read zero
  within the stated se.
- **T1 — removal test of a stated correction** (`rl-hypothesis/method.md`), offline on the 588 exports, both spawns,
  sides 550 and 1000: at the limit value then at the proposed value, beyond 2 se, on every symptom the correction
  claims. S4: the push per armed decision 20° or more off turns negative, or the off-axis logit no longer follows the
  on-axis push (`fire_bias_gradient.py`, `fire_logit_parts.py`), with the on-axis push kept above +2 se. S3: the
  correlation of the turret noise toward an off-view enemy with the advantage against its ceiling 0.096–0.233. A
  start removal test's pass did not predict learning on 577.
- **T2 — tactical training**, rule through the training gate, on the model of run 589's (row 2026-12-22), against
  588 at equal index. Probe at saves 3 to 5:
  armed fire probability 20° or more off under 0.5 (588: 0.77–0.86); early stop if it is above 0.5 at save_3, or if
  `fire` is under 0.05 shots / s near 100 k with `hit` not rising. Game match at save_5 against 588 save_5, sides
  1000 / 500, 8 matches, beyond the match-to-match sd of both: living tanks dry at 10 s under 1.00, tanks without a
  hit not above 0.98 / 0.88; for S3 the flank turn (`flank_turn.py`), its 588 reference read first.
- **Label check**: every game reading ranks the labelled checkpoints as the developer did, once one of the matched
  checkpoints is labelled.
