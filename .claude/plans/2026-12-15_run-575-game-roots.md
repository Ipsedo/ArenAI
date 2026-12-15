# Plan — roots of the game verdict on run 575, and what to remove or replace

## Goal

Each clause of the developer's verdict of 2026-12-15 on run 575 save_41 (16 tanks, side 1000,
`.claude/knowledge/game_labels.md`) has a root whose every link is measured, and either a remedy
the developer stated, passed through its removal test and its gates, or a recorded decision to
leave it. The probe and the match read a checkpoint under the conditions the developer plays, or
the decision not to is recorded.

Frame set by the developer (2026-12-15, verbatim): « on cherche une solution sans biais
d'aditivité, une correction de l'existant (pour les problèmes du jeu, et aussi les matchs et
sondes) ».

Facts live in `.claude/knowledge/runs/2026-12-14-18-45-18_ElMatador_train_575_ppo_liquid/`
(`run.md`, `matches/save_41.md`, `probes/save_41.md`); `R571` below is
`.claude/knowledge/runs/2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/matches/save_48_dump_root_cause.md`.

## Roots, as they stand

| clause | root | state |
|---|---|---|
| « désastreux », aims only close | the level-opening rule (`arenai_agent/src/core/curriculum.cpp`, `frontier_plateaued`: hit/shell slope ≤ 0 over the frontier's last 128 episodes) held the frontier on bin 1 from 297 k to 1.153 M: trained with the nearest enemy at 68 m, played at 179 m | measured; missing link: the per-bin hit/shell series the rule reads is not exported (CSV `hit` mixes bins). Not the whole of the weak aim: at the trained spacing (32 tanks, side 320) 575 s41 is under 570 s36 beyond both sds — hit / shell 0.47 against 0.51, tanks without a hit 0.28 against 0.16, dry at 10 s 0.24 against 0.06 (`matches/save_41.md`, last section); that second gap has no root yet |
| does not turn toward a flank enemy | the trained panorama encoding holds the enemy's side weakly: AUC 0.78 under 60 m and 0.65 at 60–100 m on 575 s41 (untrained 0.53 / 0.62), as on 570 / 571 / 573 (0.56–0.78); the heads receive less (0.64 / 0.53); armed / dry, mean / sampled action and spacing ruled out on 575 s41 | measured on 575 (`probes/save_41.md`); missing link: what this label can reach from these pixels — the dense bench's 0.93 is a detection AUC (enemy column against empty column), the side label never passed 0.80 under supervision — so vision against what follows it is undecided. Under 60 m 570 s36 brings the gun within 10° of a flank target in 3 s for 0.36 of the spells against 0.19 for 575 s41 at the same side AUC (0.76 / 0.78): that gap is not in the encoding's side reading (gun command and rewards confounded) |
| empties its reserve at once | an opening burst tied to the time since the start: with no enemy in the gun's field 0.5–0.7 shell/s in the first 10 s, 0.01–0.07 after 30 s; it pays at the trained spacing (first 5 shells hit for 0.85 of the tanks) and not at the game's (0.10) | measured; what tells the network it is the start is open: spawn reflex and recurrent-state transient refuted on 571 (`R571`), three leads never measured there (front-loaded reward, fresh-spawn panorama, all guns alike at step 0) |

## Decided

- Frame: subtraction or replacement of an existing piece, for the game and for the instruments
  (above).
- Standing refusals of the developer (`docs/decisions.md`), binding unless re-opened by them:
  shell regeneration or reload (2026-11-06), fire-rate limits (2026-10-25, 2026-11-09),
  non-visual enemy inputs — radar, bearing, range (2026-11-03 → 2026-12-13), categorical aim
  (2026-12-12), re-opening the panorama mask supervision (2026-12-01), any network change
  (2026-12-13).
- The four candidates of the idea scout (reloading gun, direction instead of rate, bearing ring,
  held trigger) each meet a root refuted on 575 s41 or one of these refusals
  (`matches/save_41.md`, last sections). Never trained: a 360° direction reached by a servo; a
  shell leaving after n consecutive pressed decisions (off-target presses already come in runs,
  0.72–0.79, `R571`).

## Open

| piece | gate | options |
|---|---|---|
| O1 — the level-opening rule | formulation | the window counted in episodes → counted in decisions (it stretched ×4 as episodes went 44 → 172 s; noted on 567 and 570) · the criterion « hit/shell stops rising » → another, the developer's (kills-per-tank bar dropped on 564) · the gate itself (all bins open failed on 566 under another reward) · leave |
| O2 — the flank | formulation | re-open the panorama supervision · the 360° direction with a servo · leave |
| O3 — the opening burst | formulation, after step 1 | the developer's, once the start cue is found |
| O4 — the instruments | behaviour; skill texts at « kaizen » | probe plays the mean action by default (`--deterministic` exists; sampled shows 2.5–3× the game's turret command) · probe at the game's tank count (it takes `nb_tanks` from the run's config; no option) or at sides of equal spacing (707 / 1414 at 32 tanks) · match notes lead with side 1000, the developer's setting · criterion « trouve les ennemis » (gun within 5° of any target) → the flank-turn reading (`flank_turn.py`) · the train-rule probe dropped for per-decision readings under game rules (4 min against 16 min per checkpoint) · per-bin hit/shell exported by the curriculum (training metric, CSV-only) |
| O5 — the bundled preset « PPO Liquid (easy) » = 575 save_41 (`arenai_desktop/src/core/agent_presets.cpp`) | behaviour | keep · remove · another save |

## Steps left

1. **→ The start cue of the opening burst**: ask agent `archivist` for the open section of
   `R571`, then the cheapest loop per lead, rivals side by side (skill `rl-hypothesis`). 570 s36
   fires 0.30 shell/s with no enemy in the field in the first 10 s against 0.68 for 575 s41, at
   32 tanks side 320.
2. O1 through the formulation gate: the rule drawn with its formula first, one question per
   piece. Then the removal test of the stated remedy (T1).
3. O4 through its gates, one question per independent choice; skill texts on « kaizen ».
4. O5.
5. O2, and O3 once step 1 has read.
6. Tactical training (training gate; the developer launches): the tree differs from `abdbde2a`
   by the tested variable only; verdict read in a game match led by side 1000.
7. Homes: one row per decision in `docs/decisions.md`; `docs/USAGE.md` and
   `docs/ARCHITECTURE.md` in the commit that changes the curriculum or a probe option; facts in
   the run's folder.

## Tests

Written before any code. Launches go through the launch gate.

- **T1 — removal test of the O1 remedy**: replayed offline on the per-bin hit/shell series of
  574 and 575 once exported (O4), the stated rule opens bin 2 before 600 k on both (570: bin 3
  at 617 k); at its limit value the frontier cannot be held by a rising hit/shell.
- **T2 — tactical training** (decision rule to put through the training gate): against 575
  save_41 at equal index, game match at 16 tanks side 1000, beyond both match-to-match sds:
  tanks without a hit under 0.91 ± 0.12, kills / tank above 0.07 ± 0.09, living tanks dry at
  30 s under 0.50 ± 0.08.
- **T3 — instruments**: read on 575 save_41 with the corrected defaults, the probe's turret
  joystick on a flank enemy equals the match's within their sds (0.023 against 0.015 today in
  deterministic mode), and the report's first table predicts « désastreux » for it.
- **Label check**: every reading ranks 575 save_41 at side 1000 as the developer did.
