# Plan — a dense reward in place of the event reward, against the four game symptoms

## Goal

The training reward of the base is a dense reward stated by the developer, in place of the event
reward, that passed its removal test on the four game symptoms, was trained, and is judged in a
game match against 570 save_36 and by the developer playing — or a recorded decision to leave it.
Every other open piece below is decided or recorded as left.

The base is the code of run 570 less its aim potential (`b32c5a84`): linear gun command, no dense
aim guidance. Its reference checkpoint is 570 save_36 (985 k, bins 0–3 open; the game's bundled
preset; label of 2026-12-07 « il l'utilise mais que de près »). Its reward, per decision of a
living tank (`JoltEnemyTank::get_reward`, `HIT_REWARD_SCALE` in
`arenai_agent/src/core/train_environment.cpp`):

$$r_t = 3\sum_{k \in T_t}\delta_k + K_t - \sum_{k \in R_t}\delta_k - M_t$$

$T_t$ the tank's shells landing on an enemy at $t$, $R_t$ the shells it receives, $\delta_k$ the
health fraction shell $k$ removes from the part it hits (0.1 chassis, 0.2 wheel / turret / canon),
$K_t$ = 1 on a kill, $M_t$ = 1 on its death; 0 at every other decision. Shells
(`GAME_SHELL_ECONOMY`): 10 at start, +2 per hit, 30 at most, no refill.

Frames set by the developer, verbatim: « on cherche une solution sans biais d'aditivité, une
correction de l'existant (pour les problèmes du jeu, et aussi les matchs et sondes) »
(2026-12-15); « on va repartir sur une base saine : on enlève les pensements et ajouts qui ne
règlent pas le problème intrasèquement » (2026-12-16); « je veux pas de superviser car ça serait
tricher et pour moi la solution est d'vaoir un reward (signal) dense qui guiderait la politique
et le critique » (2026-12-16); « je suis sûr qu'il y a un dénominateur commun à tous les pb
plutôt que de patcher à droite et à gauche » (2026-12-16).

Facts live in the archive: `K570` = `.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`,
`K574` = `.claude/knowledge/runs/2026-12-13-21-52-42_ElMatador_train_574_ppo_liquid/`,
`KC` = `.claude/knowledge/comparisons/2026-12-16_game-symptoms-common-cause.md`.

## The four symptoms, as they stand

No cause reaches the four with every link measured; roots complete: 0 of 4 (`KC`). Credit = slope
of the gesture's noise on the critic-free λ-return, in standard errors (se), armed decisions,
570 save_36, side 500, 16 episodes (`K570/probes/save_36_reward_batch.md`).

| symptom in game, 570 save_36 | gesture the reward has to credit | its credit under the event reward | open link |
|---|---|---|---|
| S1 — hits only close: at 16 tanks side 1000, 0.82 ± 0.08 of the tanks without a hit, kills / tank 0.07 (`K570/matches/save_36.md`) | fine lay and aligned shot beyond 100 m | fine lay at 100–150 m −0.2 se; hit / shell 0.52 / 0.38 / 0.17 / 0.06 at 0–60 / 60–100 / 100–150 / 150–250 m | at 985 k the open levels span sides 250–794, the game plays 1000 and its level opened at 1 371 k: a reward does not open a level (O1) |
| S2 — the gun swings near a target: median yaw error 1.8–2.1°, sign flips 0.6 (`K570/probes/save_36_far_cause.md` §16–21) | fine lay under 5° | +1.0 / +0.4 se at 0–60 / 60–100 m | what bounds the head's reading (1.5–1.8° where a supervised reader gets 0.88°); the network remedy is refused |
| S3 — does not turn toward a flank enemy beyond close range | turn toward an off-field enemy | +1.2 / +0.1 / +1.1 se at 0–60 / 60–100 / 100–150 m | vision against what follows it: the side is weakly held by the panorama encoding (AUC 0.76 / 0.67 under 60 m / at 60–100 m) |
| S4 — empties its reserve on the decor shapes: at side 1000, 0.59 of the shells leave 32 m or more from every enemy; living tanks dry at 30 s 0.40–0.51 (`K570/matches/save_36_void_fire.md`) | hold the fire with a shape, or nothing, in the gun's view | fire with a shape in the centre −0.035 ± 0.072 sd of the advantage (saves 9 / 19 / 36 / 56), empty centre −0.086 ± 0.046, tank on target +0.23 to +0.42; fire with the nearest 20° or more off +1.2 se | what holds the fire with an empty centre and not with a shape, under the trigger's layer |

## Decided

- This file replaces the plan of the roots of the game symptoms: the dense reward is the one
  remedy aimed at the four (plan question, 2026-12-16, « Réécrire le plan existant »).
- Supervision of any kind is refused; the remedy sought is a dense reward signal that guides the
  policy and the critic (`docs/decisions.md`, row 2026-12-16). A term of the reward enters the
  advantage and the value target.
- The base is not retrained: 570 is its reference (training gate, 2026-12-16, « Garder 570 »);
  the two codes differ by the aim potential, ≈ 0.07 % of the advantage variance on 570.
- The base (`docs/decisions.md`, rows 2026-12-16): cubic aim response removed; virtual shell
  removed with nothing in its place; landed-shell bell removed, hit pay 3 ×; bundled preset =
  570 save_36.
- Standing refusals of the developer (`docs/decisions.md`), binding unless re-opened by them: a
  fire cost or a miss cost in the reward (2026-11-07, 2026-11-09, 2026-12-13), shell regeneration
  or reload (2026-11-06), fire-rate limits (2026-10-25, 2026-11-09), non-visual enemy inputs —
  radar, bearing, range (2026-11-03 → 2026-12-13), categorical aim (2026-12-12), any network
  change (2026-12-13), a training-only signal in `arenai_model` (2026-08-17), a reward that
  differs between agents (2026-11-11).
- Discarded on a removal test, not offered again: the muzzle-judged shot $f(2q-1)$, the armed rent
  and $2h - f$ (`K570/probes/save_36_reward_ideas.md`), every pair of dense note and shell cost
  (`K570/probes/save_36_dense_shot_shell_cost.md`), the limit of a dense reward on the aim with
  the shot paid by its hit probability (`K574/probes/limit_dense_credit.md`, cubic command:
  weakened); of the five candidates of `idea-scout`, a potential on the aim level inside the
  reward and a grade per landed shell (`KC`, last section).
- The signal is chosen among whole rewards brought by agent `idea-scout`, each passed through
  agent `archivist`; the developer picks one and states it in their words (formulation gate R1,
  2026-12-16, « Des idées d'abord »).
- The event pay is a legacy of the old reward that tries to represent the goals of the game; what
  becomes of it is part of each idea, and a past error is not repeated (formulation gate R1,
  2026-12-16, « ça serait un legacy de l'ancien reward et ils essaient de représenter des buts du
  jeu. Il faut me proposer des idées car il ne faut pas non plus répéter les erreurs passées »).
- Never trained: a reward that is dense as a whole, with no event term (every dense form of runs
  344 → 575 sat beside a hit and a death term, or replaced the hit pay alone on 574); as a
  reward, the enemy kept in the field of view, the time on target, a search bonus, a health
  differential or a survival per decision; a 360° direction reached by a servo; a shell leaving
  after n consecutive pressed decisions.

## Open

| piece | gate | options |
|---|---|---|
| R1 — the dense reward, whole: what it measures at each decision and what becomes of the event pay (hit, kill, damage received, death) | formulation | candidate 1 « ennemi tenu sous le canon » (an income equal to the aim level on a visible enemy while armed; hit and kill kept, hits received dropped) · candidate 4 « secondes jusqu'au coup au but » (the four events kept, a potential on the time to a hit, driving included) · candidate 5 « qui tient qui » (per visible enemy, the tank's aim level on it minus its own on the tank; hit and hit received as a pair, death kept, kill dropped) · the developer's own. Formulas and what the archive reads against each: `KC`, last section |
| R3 — the constants of the stated signal | formulation, one question per constant | set once R1 is stated |
| R4 — the training metrics of the new reward (`r_hit`, `r_rcv` change meaning) | behaviour | set once R1 is stated |
| O1 — the level-opening rule | formulation | the window counted in episodes → counted in decisions · the criterion « hit/shell stops rising » → another, the developer's · the gate itself (all levels open failed on 566 under another reward) · leave |
| O4 — the instruments | behaviour; skill texts at « kaizen » | probe at the game's tank count (it takes `nb_tanks` from the run's config; no option) or at sides of equal spacing · match notes lead with side 1000, the developer's setting · criterion « trouve les ennemis » (gun within 5° of any target) → the flank-turn reading (`flank_turn.py`) · per-level hit/shell exported by the curriculum (training metric, CSV-only) |

## Steps left

1. **→ R1**: the developer asked for a reliable measurement that separates the candidates
   (2026-12-16, « y aurait-il un moyen de les départager avec une mesure fiable ? »). At hand: T1
   read on candidates 1, 5 and the turret part of 4, side by side, no launch; it refutes, it does
   not validate. Run on the developer's word, then they pick a candidate and state it in their
   words.
2. The stated reward to agent `archivist` if it departs from the candidate read. Then stated
   whole: the full reward after the change, what it replaces, what it removes, drawn; R3, one
   question per constant.
3. T1 on the stated reward, verdict first. Failed: « ne supprime pas la cause », the failing cells
   and what remains at the limit, back to the developer.
4. The gates of a remedy that passed: skill `design-gate` for a shared surface
   (`TrainTankEnvironment`, `model::RewardDetail`), behaviour gate for R4 and any option. The
   signal is computed in `arenai_agent`.
5. Code: `arenai_agent/src/core/train_environment.{h,cpp}`, the probe's reward export
   (`arenai_agent/probe/`), their tests; skill `final-check`; a disposable smoke run in the
   scratchpad (no NaN, saves load).
6. Homes, in the commit that makes them true: one row per decision in `docs/decisions.md`;
   `docs/USAGE.md` and `docs/ARCHITECTURE.md` for a metric or an option; the harness scripts that
   read `r_hit`, `r_rcv` or the probe's `_rewards.csv`.
7. Tactical training (training gate; the developer launches): the tree differs from `b32c5a84`
   by the reward only; T2.
8. Game match, then the developer plays; label in `.claude/knowledge/game_labels.md`, facts in the
   run's folder.
9. O1 through the formulation gate (the rule drawn with its formula first), then T3; O4 through
   its gates, one question per independent choice.

## Tests

Written before any code. Launches go through the launch gate.

- **T1 — removal test of the stated reward**, offline, no training: the stated reward replaces
  the run's reward on the sampled probe exports of 570 (`outputs/train_570_ppo_liquid/probes/`:
  saves 0, 2, 19, 36 at side 500; save_36 on true poses; save_36 at side 1000, 4 episodes), credit
  of each gesture = slope of its noise on the critic-free λ-return (γ 0.998, λ 0.95), se robust
  inside a tank life, cells of `replacement_reward_replay.py` and `shape_fire_credit.py`. Each
  cell is read at the limit value (the dense signal alone, its constants at their extreme) and at
  the proposed value. Known answer first, stop if not met: the run's own reward credits the
  aligned shot (+2.8 se) and not the shot 20° or more off (+0.5 se) on save_36.

  | symptom | cell, armed decisions | passes when |
  |---|---|---|
  | S3 | turn toward an off-field enemy (30–150° off), 0–60 / 60–100 / 100–150 m, one decision and held over 10 | above +2 se in each band under 100 m |
  | S2 | fine lay under 5°, 0–60 / 60–100 m, one decision and held over 10 | above +2 se in both bands |
  | S1 | fine lay under 5° and aligned shot, 100–150 / 150–250 m | above +2 se in both bands |
  | S4 | fire with a decor shape in the centre and nothing in the field; fire with the nearest enemy 20° or more off | under −2 sd, the empty centre under −2 sd too; under −2 se |
  | the trigger kept | fire within 2° of an enemy under 100 m | above +2 se |

  A cell passes over all the episodes with the same sign on both parities of episodes, at save_36
  and at one learning-phase save at least. The stated reward is retained iff every cell passes at
  the limit; at the proposed value the effect holds wherever it is computable. Read and reported
  with the verdict, without a threshold: the mean pay of a shell on save_0 and save_2 (under 0
  the trigger went out on runs 465 and 487, above 0 the reserve was dumped). Scope: recorded
  policies, not retrained; side 1000 too small for every cell but the shapes'; true poses on
  save_36 only (the other saves' angles are one frame late); the sampled drive command is not
  exported, so a gesture of driving toward an enemy needs a new probe export (launch gate).
- **T2 — tactical training** (decision rule to put through the training gate): against 570
  save_36 at equal index, game match at 16 tanks, sides 1000 and 500, 8 matches, seeds 0–7,
  beyond both match-to-match sds: tanks without a hit under 0.82 ± 0.08, kills / tank above
  0.07 ± 0.07, living tanks dry at 30 s under 0.40 ± 0.10, shells into the void under
  0.58 ± 0.11 (side 1000, `void_fire.py`), the flank turn (`flank_turn.py`) and the yaw error
  near a target (`match_gun_reading.py`, 1.8–2.1°) better than 570 save_36's. Early stop at
  100–150 k if `fire` is under 0.05 shots / s with `hit` not rising. Watched on the first saves:
  the dense term's share of the advantage variance (`adv_share.py`; 0.86–0.90 came with a dumped
  reserve on 568).
- **T3 — removal test of the O1 remedy**: replayed offline on the per-level hit/shell series
  once exported (O4), the stated rule opens the third level before 600 k on 574 and 575 (570:
  fourth level at 617 k); at its limit value the frontier cannot be held by a rising hit/shell.
- **Label check**: every reading ranks 570 save_36 (« que de près ») and 575 save_41
  (« désastreux », side 1000) as the developer did.
