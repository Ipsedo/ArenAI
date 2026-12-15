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
règlent pas le problème intrasèquement » (2026-12-16).

Facts live in the archive: `K570` = `.claude/knowledge/runs/2026-12-06-15-14-40_ElMatador_train_570_ppo_liquid/`,
`K571` = `.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/`,
`K575` = `.claude/knowledge/runs/2026-12-14-18-45-18_ElMatador_train_575_ppo_liquid/`.

## Roots, as they stand

| symptom on the base | measured | missing link |
|---|---|---|
| hits only close: 570 s36 at 16 tanks side 1000 leaves 0.82 ± 0.08 of the tanks without a hit, kills / tank 0.07 (`K570/matches/save_36.md`) | at 985 k its levels reach side 595, the game is played at 1000; the level-opening rule (`arenai_agent/src/core/curriculum.cpp`, `frontier_plateaued`: hit/shell slope ≤ 0 over the frontier's last 128 episodes) opened 570's levels at 164 / 352 / 617 k and held 575 on its second level from 297 k to 1.153 M | the per-level hit/shell series the rule reads is not exported (CSV `hit` mixes levels) |
| the gun swings near a target: median yaw error 1.8–2.1°, sign flips 0.6 (`K570/probes/save_36_far_cause.md` §16–21) | the swing stays with the mean action; the command ÷ 4 stops it and leaves 1.5–2.1°; the head reads the yaw error at 1.5–1.8° where a supervised reader gets 0.88° | what bounds the head's reading; the network remedy is refused (2026-12-13) |
| does not turn toward a flank enemy beyond close range | the panorama encoding holds the side weakly: AUC 0.76 / 0.67 under 60 m / at 60–100 m on 570 s36 (untrained 0.62 / 0.55), the heads receive less; the turn's credit exists and is ≈ 98 % noise per update (`K571/matches/save_48_dump_root_cause.md` M46–M50); under 60 m the gun comes within 10° of a flank target in 3 s on 0.36 of the spells (`K575/matches/save_41.md`, last section) | what the side label can reach from these pixels (the dense bench's 0.93 is a detection AUC, the label never passed 0.80 under supervision): vision against what follows it is undecided |
| empties its reserve: living tanks dry at 30 s 0.40–0.51 on 570 s36 | at 32 tanks side 320, 0.71 of the tanks fire 8 shells or more in the first 10 s, 0.30 shell/s with no enemy in the gun's field (`K575/matches/save_41.md`, last section) | what tells the network it is the start: spawn reflex and recurrent-state transient refuted on 571, three leads never measured (front-loaded reward, fresh-spawn panorama, all guns alike at step 0) |

## Decided

- The base (`docs/decisions.md`, rows 2026-12-16): cubic aim response removed; virtual shell
  removed with nothing in its place; landed-shell bell removed, hit pay 3 ×; bundled preset =
  570 save_36.
- Standing refusals of the developer (`docs/decisions.md`), binding unless re-opened by them:
  shell regeneration or reload (2026-11-06), fire-rate limits (2026-10-25, 2026-11-09),
  non-visual enemy inputs — radar, bearing, range (2026-11-03 → 2026-12-13), categorical aim
  (2026-12-12), re-opening the panorama mask supervision (2026-12-01), any network change
  (2026-12-13).
- Never trained: a 360° direction reached by a servo; a shell leaving after n consecutive
  pressed decisions.

## Open

| piece | gate | options |
|---|---|---|
| O1 — the reference of the base | training | train the base once (the developer launches) · take 570 as its reference (the base differs from 570's code by the aim potential, ≈ 0.07 % of the advantage variance on 570) |
| O2 — the level-opening rule | formulation | the window counted in episodes → counted in decisions · the criterion « hit/shell stops rising » → another, the developer's · the gate itself (all levels open failed on 566 under another reward) · leave |
| O3 — the flank | formulation | re-open the panorama supervision · the 360° direction with a servo · leave |
| O4 — the opening burst | formulation, after step 2 | the developer's, once the start cue is found |
| O5 — the instruments | behaviour; skill texts at « kaizen » | probe at the game's tank count (it takes `nb_tanks` from the run's config; no option) or at sides of equal spacing · match notes lead with side 1000, the developer's setting · criterion « trouve les ennemis » (gun within 5° of any target) → the flank-turn reading (`flank_turn.py`) · per-level hit/shell exported by the curriculum (training metric, CSV-only) · the readings that cube the command (`flank_turn_probe.py`, `off_axis_turn.py`, `lay_by_distance.py`) on a linear export |

## Steps left

1. **→ O1** through the training gate.
2. The start cue of the opening burst on 570 save_36: ask agent `archivist` for the open section
   of `K571/matches/save_48_dump_root_cause.md`, then the cheapest loop per lead, rivals side by
   side (skill `rl-hypothesis`).
3. O2 through the formulation gate: the rule drawn with its formula first, one question per
   piece. Then the removal test of the stated remedy (T1).
4. O5 through its gates, one question per independent choice; skill texts on « kaizen ».
5. O3, and O4 once step 2 has read.
6. Tactical training (training gate; the developer launches): the tree differs from `b32c5a84`
   by the tested variable only; verdict read in a game match led by side 1000.
7. Homes: one row per decision in `docs/decisions.md`; `docs/USAGE.md` and
   `docs/ARCHITECTURE.md` in the commit that changes the curriculum or a probe option; facts in
   the run's folder.

## Tests

Written before any code. Launches go through the launch gate.

- **T1 — removal test of the O2 remedy**: replayed offline on the per-level hit/shell series
  once exported (O5), the stated rule opens the third level before 600 k on 574 and 575 (570:
  fourth level at 617 k); at its limit value the frontier cannot be held by a rising hit/shell.
- **T2 — tactical training** (decision rule to put through the training gate): against 570
  save_36 at equal index, game match at 16 tanks side 1000, beyond both match-to-match sds:
  tanks without a hit under 0.82 ± 0.08, kills / tank above 0.07 ± 0.07, living tanks dry at
  30 s under 0.40 ± 0.10.
- **Label check**: every reading ranks 570 save_36 (« que de près ») and 575 save_41
  (« désastreux », side 1000) as the developer did.
