# Plan — roots of the game symptoms, from the base without compensations

## Goal

Each game symptom below has a root whose every link is measured on the base, and either a remedy
the developer stated, passed through its removal test and its gates, or a recorded decision to
leave it.

The base is the code of run 570 less its aim potential (`b32c5a84`): linear gun command, a hit
pays 3 × the model's damage pay, no dense aim guidance. Its reference checkpoint is 570 save_36
(985 k, bins 0–3 open; the game's bundled preset; label of 2026-12-07 « il l'utilise mais que de
près »).

Frames set by the developer, verbatim: « on cherche une solution sans biais d'aditivité, une
correction de l'existant (pour les problèmes du jeu, et aussi les matchs et sondes) »
(2026-12-15); « on va repartir sur une base saine : on enlève les pensements et ajouts qui ne
règlent pas le problème intrasèquement » (2026-12-16); « je veux pas de superviser car ça serait
tricher et pour moi la solution est d'vaoir un reward (signal) dense qui guiderait la politique
et le critique » (2026-12-16); « je suis sûr qu'il y a un dénominateur commun à tous les pb
plutôt que de patcher à droite et à gauche » (2026-12-16).

Facts live in the archive: `K570` = `.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`,
`K571` = `.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/`,
`K575` = `.claude/knowledge/runs/2026-12-14-18-45-18_ElMatador_train_575_ppo_liquid/`.

## Roots, as they stand

| symptom on the base | measured | missing link |
|---|---|---|
| hits only close: 570 s36 at 16 tanks side 1000 leaves 0.82 ± 0.08 of the tanks without a hit, kills / tank 0.07 (`K570/matches/save_36.md`) | at 985 k its open levels span sides 250–794 (bounds 250 / 334 / 445 / 595 / 794 / 1 060 / 1 414), the game is played at 1000 and the level that holds it opened at 1 371 k on 570; the level-opening rule (`arenai_agent/src/core/curriculum.cpp`, `frontier_plateaued`: hit/shell slope ≤ 0 over the frontier's last 128 episodes) opened 570's levels at 164 / 352 / 617 k and held 575 on its second level from 297 k to 1.153 M | the per-level hit/shell series the rule reads is not exported (CSV `hit` mixes levels) |
| the gun swings near a target: median yaw error 1.8–2.1°, sign flips 0.6 (`K570/probes/save_36_far_cause.md` §16–21) | the swing stays with the mean action; the command ÷ 4 stops it and leaves 1.5–2.1°; the head reads the yaw error at 1.5–1.8° where a supervised reader gets 0.88° | what bounds the head's reading; the network remedy is refused (2026-12-13) |
| does not turn toward a flank enemy beyond close range | the panorama encoding holds the side weakly: AUC 0.76 / 0.67 under 60 m / at 60–100 m on 570 s36 (untrained 0.62 / 0.55), the heads receive less; the turn's credit exists and is ≈ 98 % noise per update (`K571/matches/save_48_dump_root_cause.md` M46–M50); under 60 m the gun comes within 10° of a flank target in 3 s on 0.36 of the spells (`K575/matches/save_41.md`, last section) | what the side label can reach from these pixels (the dense bench's 0.93 is a detection AUC, the label never passed 0.80 under supervision): vision against what follows it is undecided |
| empties its reserve: living tanks dry at 30 s 0.40–0.51 on 570 s36 | at side 1000, 0.59 of the shells leave 32 m or more from every enemy and 0.59 of the tanks fire 0–2 shells in the first 10 s: no opening burst; the same matches without the 120 decor shapes: void share 0.23 ± 0.11, dry at 30 s 0.15 ± 0.10, hit / shell 0.14 → 0.29; at side 500 dry at 30 s 0.51 → 0.33, dry at 60 s unchanged (0.56–0.60), spent in fights at hit / shell 0.33–0.40; a shell on a shape costs what a shell on the ground costs, and the policy is sure of firing (`p_fire` ≥ 0.5) on 0.060 of the decisions with a shape in the view's centre against 0.001 with an empty centre; the image tells a shape from a tank (AUC 0.989 from the central 96 × 96 px), the policy's head inputs less (0.963); per encounter the sure fire at a shape falls 0.211 → 0.058 from save_9 to save_56, within noise from save_36, while the shells into the void per tank stay at 6.1–7.7 in game; under train rules the shapes take 0.015–0.022 of the shells at side 500 at every save (0.050 ± 0.018 at side 1000) while 0.59–0.92 of the tank-episodes run dry on shells sent toward tanks; the fire at a shape is not tied to the episode's start at save_36; the game's side 1000 with 16 tanks holds 8 times more shapes per tank than a side-500 arena of 32; the decision to fire at a shape receives no credit told from zero at saves 9 / 19 / 36 / 56 (fire against hold, sd of the advantage: −0.035 ± 0.072 over the four, empty centre −0.086 ± 0.046, tank on target +0.23 to +0.42 up to save_36), a rollout holds 30–95 such decisions and 6–10 shells at a shape, and in the trigger's own layer the shape decisions give 0.006 ± 0.032 of what moves the trigger on a shape (`K570/matches/save_36_void_fire.md`) | what holds the fire with an empty centre and not with a shape, in the layers under the trigger's (the gradient probe has no target « shape in the centre »); whether the shapes' weight in what the training sees (one shell in fifty) is why the fall stops at 0.06: a lead, no variable changed; that the fire stops when the features separate a shape from a tank; a policy trained without the shapes; runs 558 / 559 (main-view mask supervised) put 0.12–0.18 of their shells into the void, the supervision as the reason not established |

## Decided

- The base is not retrained: 570 is its reference (training gate, 2026-12-16, « Garder 570 »);
  the two codes differ by the aim potential, ≈ 0.07 % of the advantage variance on 570.
- The base (`docs/decisions.md`, rows 2026-12-16): cubic aim response removed; virtual shell
  removed with nothing in its place; landed-shell bell removed, hit pay 3 ×; bundled preset =
  570 save_36.
- Standing refusals of the developer (`docs/decisions.md`), binding unless re-opened by them:
  shell regeneration or reload (2026-11-06), fire-rate limits (2026-10-25, 2026-11-09),
  non-visual enemy inputs — radar, bearing, range (2026-11-03 → 2026-12-13), categorical aim
  (2026-12-12), re-opening the panorama mask supervision (2026-12-01), any network change
  (2026-12-13).
- The muzzle-judged shot is discarded on its removal test (`docs/decisions.md`, row 2026-12-16).
- Supervision of any kind is refused; the remedy sought is a dense reward signal that guides the
  policy and the critic, stated by the developer (`docs/decisions.md`, row 2026-12-16). The
  candidates of a cause common to the four symptoms and the dense forms already trained:
  `.claude/knowledge/comparisons/2026-12-16_game-symptoms-common-cause.md`.
- Never trained: a 360° direction reached by a servo; a shell leaving after n consecutive
  pressed decisions.

## Open

| piece | gate | options |
|---|---|---|
| O1 — the level-opening rule | formulation | the window counted in episodes → counted in decisions · the criterion « hit/shell stops rising » → another, the developer's · the gate itself (all levels open failed on 566 under another reward) · leave |
| O2 — the flank | formulation | re-open the panorama supervision · the 360° direction with a servo · leave |
| O3 — the fire at the decor shapes | formulation | the developer's remedy, through its removal test (T3) · leave |
| O4 — the instruments | behaviour; skill texts at « kaizen » | probe at the game's tank count (it takes `nb_tanks` from the run's config; no option) or at sides of equal spacing · match notes lead with side 1000, the developer's setting · criterion « trouve les ennemis » (gun within 5° of any target) → the flank-turn reading (`flank_turn.py`) · per-level hit/shell exported by the curriculum (training metric, CSV-only) |

## Steps left

1. **→ O3**: the developer's decision on the fire at the decor shapes, its credit read
   (`K570/matches/save_36_void_fire.md`, last section). A stated remedy goes through T3 and its
   gates (skill `rl-hypothesis`).
2. O1 through the formulation gate: the rule drawn with its formula first, one question per
   piece. Then the removal test of the stated remedy (T1).
3. O4 through its gates, one question per independent choice; skill texts on « kaizen ».
4. O2.
5. Tactical training (training gate; the developer launches): the tree differs from `b32c5a84`
   by the tested variable only; verdict read in a game match led by side 1000.
6. Homes: one row per decision in `docs/decisions.md`; `docs/USAGE.md` and
   `docs/ARCHITECTURE.md` in the commit that changes the curriculum or a probe option; facts in
   the run's folder.

## Tests

Written before any code. Launches go through the launch gate.

- **T1 — removal test of the O1 remedy**: replayed offline on the per-level hit/shell series
  once exported (O4), the stated rule opens the third level before 600 k on 574 and 575 (570:
  fourth level at 617 k); at its limit value the frontier cannot be held by a rising hit/shell.
- **T2 — tactical training** (decision rule to put through the training gate): against 570
  save_36 at equal index, game match at 16 tanks side 1000, beyond both match-to-match sds:
  tanks without a hit under 0.82 ± 0.08, kills / tank above 0.07 ± 0.07, living tanks dry at
  30 s under 0.40 ± 0.10.
- **T3 — removal test of the O3 remedy**: game match of 570 save_36, 16 tanks, sides 1000 and
  500, 8 matches, read with `void_fire.py` and `match_metrics.py`. Its limit is read: without the
  shapes the void share at side 1000 is 0.23 ± 0.11 and the living tanks dry at 30 s 0.15 ± 0.10,
  against 0.58 ± 0.11 and 0.40 ± 0.10 in game. A remedy that needs a retrained policy goes to T2.
- **Label check**: every reading ranks 570 save_36 (« que de près ») and 575 save_41
  (« désastreux », side 1000) as the developer did.
