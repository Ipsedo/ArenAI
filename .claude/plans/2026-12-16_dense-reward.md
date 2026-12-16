# Plan — corrections of the four game symptoms, judged by a validated evaluator

## Goal

Each of the four game symptoms of the base has a correction stated by the developer, passed through an evaluator
whose cells were validated on known answers where such cells exist, trained, and judged in a game match against 570
save_36 and by the developer playing — or a recorded decision to leave it.

The base is the code of run 570 less its aim potential (`b32c5a84`): linear gun command. Reference checkpoint 570
save_36 (985 k, bins 0–3 open; the game's bundled preset; label of 2026-12-07 « il l'utilise mais que de près »).
Reward per decision of a living tank (`JoltEnemyTank::get_reward`, `HIT_REWARD_SCALE` in
`arenai_agent/src/core/train_environment.cpp`):

$$r_t = 3\sum_{k \in T_t}\delta_k + K_t - \sum_{k \in R_t}\delta_k - M_t$$

$T_t$ the tank's shells landing on an enemy at $t$, $R_t$ the shells it receives, $\delta_k$ the health fraction shell
$k$ removes (0.1 chassis, 0.2 wheel / turret / canon), $K_t$ = 1 on a kill, $M_t$ = 1 on its death. Shells: 10 at
start, +2 per hit, 30 at most, no refill. Training episode: 32 tanks, ends all dead, all dry (living tanks' values
cut), or 180 s; game match: 16 tanks, 300 s.

Archive: `K570` = `.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`,
`KC` = `.claude/knowledge/comparisons/2026-12-16_game-symptoms-common-cause.md`.

## The four symptoms and what the evaluator can say of each

Credit = slope of the gesture's noise on a return, in se robust inside a tank life, 570 exports side 500
(`K570/probes/judge_positive_control.md`).

| symptom in game, 570 save_36 | gesture | evaluator | what it says today |
|---|---|---|---|
| S1 hits only close (side 1000: 0.82 of tanks without a hit, hit / shell 0.06 at 150–250 m) | fine lay and aligned shot beyond 100 m | none valid: far cells unreadable at side 500 | — |
| S2 gun swings near a target (yaw error 1.8–2.1°, flips 0.6, gain 1.8) | fine lay under 5° | corrected cell, one step only: an oracle passes it at saves 9 / 19, nothing passes it on the λ-return, saves 36 / 56 under the power (σ 0.04, ≈ 0.15° per decision) | the event reward credits the lay at saves 9 / 19 (+3.2 to +3.5 se, λ-return) — « the reward does not credit the fine lay » not established |
| S3 no turn toward a flank enemy | turn 30–150° off | valid: an oracle passes it (+1.9 to +36 se) | event reward: +1.2 / +0.1 / +1.1 se at 0–60 / 60–100 / 100–150 m on save_36 |
| S4 reserve emptied (side 1000: 0.59 of shells into the void, dry at 30 s 0.40–0.51) | hold the fire off target, at a shape, at nothing | none valid: the fire cells fail the label check 2 of 3 with 561 / 575 rebuilt from their commits (561's potential moves no fire cell; 575 charges the shot 20° off, −1.8 to −4.5 se, its game reserve the worst) | — |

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
- S4 correction, decor at the game's density (formulation gate, 2026-12-16, « Formes dans le carré des tanks »,
  « 1,875 × tanks, arrondi », « Tirage uniforme, comme aujourd'hui »): coded in `arenai_core/src/environment.cpp`,
  shared with the game; `docs/decisions.md` row. Changes the arena of every match: 570 save_36 is re-matched in it.
- S3 correction, an aim potential on the real trajectory (formulation gate, 2026-12-16: « Relief et décor », « Le plus
  proche vivant », « Dans la récompense », « Toujours », « c = 7 », « Épave = décor », « Φ = 0 » with no living enemy;
  behaviour gate: « Constante privée », « Φ moyen et part »; design gate: « Liste d'ignorés », « γ de l'agent »,
  « Nouvelle classe »): coded in `train_environment.cpp` (`aim_error.cpp`, `BaseTanksEnvironment::clears_scenery`,
  `AbstractPhysicEngine::ray_cast(from, to, ignored)`, `AbstractTorchAgentFactory::discount_factor()`, CSV `phi`,
  `phi_share`), `docs/decisions.md` row. Bench: +7 ms per decision of the environment step at 32 tanks (21.7 vs
  14.7 ms). Joins the one training (« Dans l'entraînement unique »). Evidence, 570 replays: with the critic the turn
  is credited from c ≈ 7 and the aligned shot at save_9 falls to +0.8 se (dilution, not a charge); the decor clearance
  was never replayed (no shape positions in the exports); 568's advantage-only potential at 0.86–0.90 of the advantage variance came with an
  emptied reserve (`K570/probes/potential_placement_critic.md`, `flank_turn_income_vs_potential.md`).
- S3, refuted by T1 on 570 and not coded: hit pay handed back to the angle-closing decisions (A, three forms); income
  B, alone or with the potential; distance-weighted means of the enemies (`K570/probes/flank_turn_*.md`).
- Run 576 launched with S3 and S4 only, S1 and S2 left to its verdict: the developer's intuition that these
  corrections also treat S1 and S2 (2026-12-16); offline, the coded potential misses the corrected lay cell by one cell
  (save_19 0–60 m +1.8 se; `K570/probes/potential_placement_critic.md`, last section). Training gate (2026-12-16):
  decision rule T2 as written (« Règle T2 du plan »), run to its end without early stop (« Jusqu'au bout »), judged at
  the saves the developer picks; smoke run: config equal to 570's but `aim_shaping_scale` (removed with the base).
- One training for all the corrections (training gate, 2026-12-16, « un entraînement coûte trop cher on lancera avec
  toutes les résolutions en même temps »): the corrections are confounded in it; T2 judges the whole, not each.
- The base (`docs/decisions.md`, rows 2026-12-16): cubic aim response removed; virtual shell removed; landed-shell bell
  removed, hit pay 3 ×; bundled preset = 570 save_36.
- Standing refusals (`docs/decisions.md`), binding unless re-opened by the developer: a fire or miss cost, fixed or
  adaptive, which includes an income weighted by shells left (2026-11-07, 2026-11-09, 2026-12-13); shell regeneration
  (2026-11-06); fire-rate limits (2026-10-25, 2026-11-09); non-visual enemy inputs (2026-11-03 → 2026-12-13); categorical
  aim (2026-12-12); any network change (2026-12-13); a training-only signal in `arenai_model` (2026-08-17); a reward
  that differs between agents (2026-11-11); supervision of any kind (2026-12-16); a non-potential aim reward
  (2026-11-11); a separate credit per head (2026-11-24, 2026-12-06).
- Not offered again: AR(1) exploration noise (533–538); GAE λ above 0.95 as a turn lever (replay 571 M6). Their
  evidence rests on the turn cells, which stand.

## Open

| piece | gate | options |
|---|---|---|
| R1 — one correction per symptom S1, S2, stated by the developer (S3, S4 decided) | formulation gate per correction | round-3 candidates (`KC`, last section): range duels (never done, no refusal) · the developer's own · leave |
| R2 — training / game gaps as causes | training gate per gap | episode horizon (30–33 s training vs 300 s match), decor per tank, 32 vs 16 tanks, side 1000 opened at 1.37 M; each a single-variable training against 570 |
| O1 — the level-opening rule | formulation | the window in episodes → in decisions · the criterion « hit/shell stops rising » → another · the gate itself · leave |
| O4 — the instruments | behaviour; skill texts at « kaizen » | probe at the game's tank count or equal spacing · match notes lead with side 1000 · flank-turn reading as the target-finding criterion · per-level hit/shell exported by the curriculum (CSV-only) |

## Steps left

1. **→ Run 576** (the developer launches): archive folder by `run_identity.py` while it runs; `phi_share` and `fire`
   read on the CSV from the start (568: 0.86–0.90 of the advantage with an emptied reserve).
2. T2 at the saves the developer picks: 570 save_36 re-matched in the new arena, then 576 against it; game match, then
   the developer plays; label in `.claude/knowledge/game_labels.md`.
3. A symptom T2 leaves open: R1 / R2 for it — the developer states its correction; agent `archivist`; the evaluator J1
   where valid; gates; code, tests, `final-check`, smoke run; homes in the same commit; a training.
4. O1, O4 through their gates.

## Tests

Written before any code. Launches go through the launch gate.

- **T0 — known answers of the evaluator**, before any reading, stop if not met: the run's reward on
  `save_36_side500_ep16_allframes` credits the aligned shot +2.8 se and the shot 20° off +0.5 se; the oracle income
  $-|y_{t+1}|/180$ passes the turn cells and the corrected lay cell one step at save_19 (`judge_validation.py`).
- **T1 — removal test of a stated reward**, offline on the 570 exports (`dense_candidates_replay.py`,
  `judge_validation.py`): read at the limit and at the proposed value, all episodes and both parities.

  | symptom | cell | passes when |
  |---|---|---|
  | S3 | turn 30–150° off, 0–60 / 60–100 m, instant or held over 10, λ-return | above +2 se in each band (done: the potential passes from c ≈ 7, the aligned shot does not) |
  | S2 | corrected lay under 5°, 0–60 / 60–100 m, one step, saves 9 and 19 | above +2 se where the oracle is; then T2-lay |
  | trigger kept | fire within 2° under 100 m, λ-return | above +2 se |

  S1 (far bands unreadable at side 500) and S4 (fire cells failed the label check) have no offline cell: judged in T2
  only.
- **T2-lay — short training of a lay correction**: against 570 at equal index (first saves), probe side 500, true
  geometry: median yaw error near a target under 570's (1.8–2.1°) and sign flips under 0.6, beyond seed spread.
- **T2 — tactical training** (decision rule through the training gate): against 570 save_36 at equal index, game
  match at 16 tanks, sides 1000 and 500, 8 matches, seeds 0–7, beyond both match-to-match sds: tanks without a hit
  under 0.82 ± 0.08, kills / tank above 0.07 ± 0.07, living tanks dry at 30 s under 0.40 ± 0.10, shells into the void
  under 0.58 ± 0.11 (side 1000, `void_fire.py`), the flank turn (`flank_turn.py`) and the yaw error near a target
  (`match_gun_reading.py`, 1.8–2.1°) better than 570 save_36's; the potential's share of the reward variance read on
  the CSV (568: 0.86–0.90 of the advantage came with an emptied reserve). Early stop at 100–150 k if `fire` is under 0.05 shots / s
  with `hit` not rising.
- **T3 — removal test of the O1 remedy**: on the per-level hit/shell series once exported (O4), the stated rule opens
  the third level before 600 k on 574 and 575 (570: fourth level at 617 k).
- **Label check**: every reading ranks 570 save_36 (« que de près ») and 575 save_41 (« désastreux », side 1000) as
  the developer did.
