# Plan — corrections of the four game symptoms, judged by a validated evaluator

## Goal

Each of the four game symptoms has a correction stated by the developer, passed through an evaluator whose cells were
validated on known answers where such cells exist, trained, and judged in a game match against 570 save_36 and by the
developer playing — or a recorded decision to leave it.

Reference checkpoint 570 save_36 (985 k, bins 0–3 open; the game's bundled preset; label of 2026-12-07 « il l'utilise
mais que de près »). Current code = run 580's (`66e9a1a0`): 570's base (linear gun command, no virtual shell, hit pay
3 ×), decor on the fixed 2000 m square, aim potential on the real trajectory at $c$ = 1, liquid state restarted at
episode starts in the chunk re-run, episode ended when no shell in flight can reach a tank. Reward per decision of a
living tank (`JoltEnemyTank::get_reward`, `arenai_agent/src/core/train_environment.cpp`):

$$r_t = 3\sum_{k \in T_t}\delta_k + K_t - \sum_{k \in R_t}\delta_k - M_t + c\,(\gamma\Phi_{t+1}(1 - \text{end}_t) - \Phi_t)$$

$T_t$ the tank's shells landing on an enemy at $t$, $R_t$ the shells it receives, $\delta_k$ the health fraction shell
$k$ removes (0.1 chassis, 0.2 wheel / turret / canon), $K_t$ = 1 on a kill, $M_t$ = 1 on its death, $\Phi = -\varepsilon/\pi$
the aim potential ($\varepsilon$ the gun axis off the launch direction to the nearest living enemy), $c$ = 1. Shells: 10
at start, +2 per hit, 30 at most, no refill. Training episode: 32 tanks, ends all dead, all dry with no shell able to
reach a tank, or 180 s; game match: 16 tanks, 300 s.

Archive: `K570` = `.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`,
`K576` = `.claude/knowledge/runs/2026-12-16-15-31-56_ElMatador_train_576_ppo_liquid/`,
`K580` = `.claude/knowledge/runs/2026-12-17-10-49-30_ElMatador_train_580_ppo_liquid/`,
`KC` = `.claude/knowledge/comparisons/2026-12-16_game-symptoms-common-cause.md`.

## The four symptoms and what the evaluator can say of each

Credit = slope of the gesture's noise on a return, in se robust inside a tank life, 570 exports side 500
(`K570/probes/judge_positive_control.md`).

| symptom in game, 570 save_36 | gesture | evaluator | correction, state |
|---|---|---|---|
| S1 hits only close (side 1000: 0.82 of tanks without a hit, hit / shell 0.06 at 150–250 m) | fine lay and aligned shot beyond 100 m | none valid: far cells unreadable at side 500 | none stated |
| S2 gun swings near a target (yaw error 1.8–2.1°, flips 0.6, gain 1.8) | fine lay under 5° | corrected cell, one step only: an oracle passes it at saves 9 / 19, nothing passes it on the λ-return, saves 36 / 56 under the power | none stated; « the reward does not credit the fine lay » not established |
| S3 no turn toward a flank enemy | turn 30–150° off | valid: an oracle passes it (+1.9 to +36 se) | aim potential $c$ = 1, trained in 577–580; no game reading of the flank turn yet |
| S4 reserve emptied (side 1000: 0.59 of shells into the void, dry at 30 s 0.40–0.51) | hold the fire off target, at a shape, at nothing | none valid: the fire cells fail the label check 2 of 3 | decor in the tanks' square removed (576 / 577 flat); none in place |

## Runs since the plan, in game

| run | single variable | game |
|---|---|---|
| 576 / 577 | decor in the tanks' square (+ potential $c$ = 7, then 1) | not matched: training flat (row 24 hit 0.034) |
| 578 | decor back on the fixed 2000 m square | not matched |
| 579 | liquid state restarted at episode starts | s5 / s7: alive dry at 10 s 0.78 / 0.79, 0.30 / 0.47 |
| 580 | episode ended when no shell can reach a tank | stopped 2026-12-18 at save_26 (713 k; bin 1 at 95 k, bin 2 at 474 k vs 570 352 k). s5 / s7 / s11 worse than 570 s36 on every criterion: alive dry at 10 s 0.72 / 0.65, 0.56 / 0.63, 0.53 / 0.58 vs 0.12 / 0.17 |

On 580 (`K580/run.md`): the gun held low at s11 (−30.5° deterministic, side 1000) is a passing peak of the armed
elevation command, back to −5.8° at s12; neither the canon α floor nor the −1 entropy target explains it. The dump
stands at s12 (reserve emptied in 0.67 / 0.80 of tank-episodes, first empty at 8–10 s). Canon σ collapses from s21
(0.19 → 0.06 at s26). The episode cut is necessary for neither symptom (579 matches); the opening salvo already missed
on 570 / 571.

## Decided

- Frames of the developer, verbatim: « on cherche une solution sans biais d'aditivité, une correction de l'existant »
  (2026-12-15); « on va repartir sur une base saine : on enlève les pensements et ajouts qui ne règlent pas le problème
  intrasèquement » (2026-12-16); « je veux pas de superviser car ça serait tricher » (2026-12-16); « c'est qu'alors il
  y a plusieurs problèmes et donc plusieurs corrections / solutions à envisager » (2026-12-16, R1 after round 2).
- Several corrections, one per problem, in place of one dense reward for the four (R1, 2026-12-16).
- The evaluator is validated before any idea is judged by it (« Valider le juge », 2026-12-16).
- J1, the lay evaluator: the corrected cell read one step at saves 9 and 19 to discard early, then a short training
  read on the yaw error and the gun's sign flips at equal index against 570 (behaviour gate, 2026-12-16, « Les deux »).
- J2, the fire evaluator: the fire cells are kept iff they rank 574, 570, 575 and 561 / 557 as the game did
  (behaviour gate, 2026-12-16, « Reproduire 561/575 »). Applied: failed, not kept (`K570/probes/judge_positive_control.md`,
  last section). S1 and S4 are judged in T2 only.
- The base is not retrained: 570 is its reference (training gate, 2026-12-16, « Garder 570 »).
- S3 correction, the aim potential on the real trajectory (formulation, behaviour and design gates of 2026-12-16;
  `docs/decisions.md` rows), $c$ = 1 (row 2026-12-16, removal test read at the start).
- Single-variable trainings from 577 on: 577 ($c$ = 1), 578 (decor on the fixed square), 579 (chunk reset fix), 580
  (episode cut), each against its predecessor (`docs/decisions.md`, `.claude/knowledge/INDEX.md`).
- Standing refusals (`docs/decisions.md`), binding unless re-opened by the developer: a fire or miss cost, fixed or
  adaptive, which includes an income weighted by shells left (2026-11-07, 2026-11-09, 2026-12-13); shell regeneration
  (2026-11-06); fire-rate limits (2026-10-25, 2026-11-09); non-visual enemy inputs (2026-11-03 → 2026-12-13); categorical
  aim (2026-12-12); any network change (2026-12-13); a training-only signal in `arenai_model` (2026-08-17, one accepted
  exception 2026-12-17: `can_still_hit`); a reward that differs between agents (2026-11-11); supervision of any kind
  (2026-12-16); a non-potential aim reward (2026-11-11); a separate credit per head (2026-11-24, 2026-12-06); a muzzle-
  judged shot term (2026-12-16).
- No training-seed repeat of 579 / 580 to separate the episode cut from seed noise (training gate, 2026-12-18, « pas de seconde graine on passe à la suite »).
- Not offered again: AR(1) exploration noise (533–538); GAE λ above 0.95 as a turn lever (replay 571 M6).

## Open

| piece | gate | options |
|---|---|---|
| S4 — cause of the dump | none until a chain is measured | `K580/probes/trigger_level_cause.md`: at equal index 580 dumps from a higher trigger level in every gun state (vs 579 s7, the episode cut only: +6.0 se emptied by 10 s, one seed each); three credit chains refuted; cut vs seed undecided, left so (no seed repeat) |
| R1 — one correction per symptom S1, S2, S4, stated by the developer | formulation gate per correction | round-3 candidates (`KC`, last section): range duels (never done, no refusal) · the developer's own · leave |
| R2 — reach the game's sides without losing the near-side start | formulation, design, training gates | kept (2026-12-19): tank count descending on a fixed 500 m side, levels 96, 67, 47, 33, 23, 16 (ratio 0.70) opened by 580's frontier rule without mixing (96 = 580's start density, start signal measured equal); open: the CLI and defaults, the shared surfaces (`nb_tanks` fixed at construction), the training gate. Archive: `comparisons/2026-12-19_game-sides-start-signal.md` |
| O1 — the level-opening rule | formulation | the window in episodes → in decisions · the criterion « hit/shell stops rising » → another · the gate itself · leave |
| O4 — the instruments | behaviour; skill texts at « kaizen » | probe at the game's tank count or equal spacing · match notes lead with side 1000 · flank-turn reading as the target-finding criterion · per-level hit/shell exported by the curriculum (CSV-only) |

## Steps left

1. **→** On what M1 and its follow-up show (`K580/probes/opening_shots.md`, `trigger_level_cause.md`: 580's dump is a
   higher trigger level than 579 / 570 at equal index, no measured credit pays the shot, cut vs seed undecided):
   the developer states the S4 correction (R1); agent `archivist`; its removal test where an
   evaluator holds; gates; code, tests, `final-check`, smoke run; homes in the same commit; a training.
2. T2 on that training at the saves the developer picks; game match, then the developer plays; label in
   `.claude/knowledge/game_labels.md`.
3. S1, S2: R1 / R2 for each. O1, O4 through their gates.

## Tests

Written before any code. Launches go through the launch gate.

- **T0 — known answers of the evaluator**, before any reading, stop if not met: the run's reward on
  `save_36_side500_ep16_allframes` credits the aligned shot +2.8 se and the shot 20° off +0.5 se; the oracle income
  $-|y_{t+1}|/180$ passes the turn cells and the corrected lay cell one step at save_19 (`judge_validation.py`).
- **T1 — removal test of a stated reward**, offline on the 570 exports (`dense_candidates_replay.py`,
  `judge_validation.py`), or at the start of a training (`K576/probes/start_evaluator_validation.md`): read at the
  limit and at the proposed value, all episodes and both parities.

  | symptom | cell | passes when |
  |---|---|---|
  | S3 | turn 30–150° off, 0–60 / 60–100 m, instant or held over 10, λ-return | above +2 se in each band |
  | S2 | corrected lay under 5°, 0–60 / 60–100 m, one step, saves 9 and 19 | above +2 se where the oracle is; then T2-lay |
  | trigger kept | fire within 2° under 100 m, λ-return | above +2 se |

  S1 (far bands unreadable at side 500) and S4 (fire cells failed the label check) have no offline cell: judged in T2
  only. The start removal test's pass did not predict learning on 577.
- **T2-lay — short training of a lay correction**: against 570 at equal index (first saves), probe side 500, true
  geometry: median yaw error near a target under 570's (1.8–2.1°) and sign flips under 0.6, beyond seed spread.
- **T2 — tactical training** (decision rule through the training gate): against 570 save_36, game match at 16 tanks,
  sides 1000 and 500, 8 matches, seeds 0–7, beyond both match-to-match sds: tanks without a hit under 0.82 ± 0.08,
  kills / tank above 0.07 ± 0.07, living tanks dry at 30 s under 0.40 ± 0.10, shells into the void under 0.58 ± 0.11
  (side 1000, `void_fire.py`), the flank turn (`flank_turn.py`) and the yaw error near a target (`match_gun_reading.py`,
  1.8–2.1°) better than 570 save_36's; the potential's share of the reward variance read on the CSV (`phi_share`).
  Early stop at 100–150 k if `fire` is under 0.05 shots / s with `hit` not rising.
- **T3 — removal test of the O1 remedy**: on the per-level hit/shell series once exported (O4), the stated rule opens
  the third level before 600 k on 574 and 575 (570: fourth level at 617 k).
- **Label check**: every reading ranks 570 save_36 (« que de près ») and 575 save_41 (« désastreux », side 1000) as
  the developer did.
