# Plan — idea A: train in the game's world

## Goal

Idea A (`KC`, round 4) is trained once whole — the game's tank count, the game's spawn sides, the game's decor density
per tank, no spacing curriculum — and judged in a game match against 570 save_36, then by the developer playing; or a
recorded decision to leave it. Parent plan: `2026-12-16_game-symptoms.md`, piece R2.

`KC` = `.claude/knowledge/comparisons/2026-12-16_game-symptoms-common-cause.md`; `K570`, `K580` as in the parent plan.

## Idea A, the scout's statement

The game is mostly made of three situations — nearest enemy far (S1), the only near enemy on the flank with nothing
ahead (S3), a decor shape in the gun's view (S4). Training rarely shows them, so their share of the gradient is small;
the agent reads them (shape vs tank AUC 0.963 at the heads' input, flank side AUC 0.76 under 60 m) but does not act on
them. Made frequent, their credit adds up. Leaves the aimed far misses (vision blurs the target to 2.2° / 5.3° at
100–200 / 200–400 m).

## Training world against game world, in the code at `0b7f910d`

| piece | training (580's config) | game / match | A |
|---|---|---|---|
| tanks | `--nb_tanks` 32 (`arenai_agent/src/main.cpp`) | 16 + player (`settings.h` 16; match `--nb_tanks` 16 + idle player) | the game's count |
| spawn side | 250–1414 m, 6 geometric bins, frontier opened on a hit/shell plateau (`LearningProgressCurriculum`) | 500 default, 1000 in matches (`settings.h`, `match.cpp`) | the game's sides, from the start |
| spacing | dart throwing, $d_{min} = 0.6\,\text{side}/\sqrt{N}$ (`spaced_positions`) | same law: 75 m at side 500, 150 m at 1000 | follows from count and side |
| decor | 30 per kind × 4 = 120 shapes over the fixed 2000 m square (`environment.cpp`), shared with the game | same | follows: at 16 tanks and side 1000, 30 shapes in the square, 1.875 per tank = the game's; at side 500, 0.47 |
| episode | ends all dead, all dry with no reachable shell, or 180 s (5400 steps) | 300 s | not in A |

Fact for the plan: the decor needs no code. The fixed 2000 m square already gives the game's density per tank once the
count and the side are the game's; the 8× gap comes from 32 tanks on small sides.

## Pieces already trained alone (`KC`, round 4)

566 (no spacing curriculum, sides 250–1414): ≈ 80 k behind 565. 576 / 577 (decor per tank, curriculum kept, crowded
at side 250): flat. 557 / 560 (all sides from the start): 0.56 / 0.67 shells into the void at side 1000. 16 tanks:
452 and before, code void today. The three together: never.

## Premise, read on 570 save_36 (`KC`, Measured for A)

| share of decisions | training rules, 32 tanks side 500 | game, 16 tanks side 500 | game, 16 tanks side 1000 |
|---|---|---|---|
| flank-only, nearest under 60 m | 0.006 | 0.002 | 0.002 |
| nearest beyond 150 m | 0.071 | 0.353 | 0.709 |

A's mechanism is refuted for S3 (the flank-only situation is rarer in the game) and stands for S1. S4 (shape in the
gun's view) not read. What A can still reach: S1, and S4 through the decor density.

## Decided

- The developer keeps idea A for its own plan (2026-12-18, `0b7f910d`).
- Formulation gates, 2026-12-18: F1 16 tanks in training; F2 spawn side $\sim \mathcal{U}[500, 1000]$ per episode;
  F3 no spawn curriculum, removed from the code (`LearningProgressCurriculum`, its CLI options and CSV metrics), not
  only switched off; F4 episode cap 180 s kept.
- B1, training gate 2026-12-18: base = today's code (580's, episode cut kept).
- C1, confound gate 2026-12-18: count, sides and curriculum removal trained together, imposed by the developer
  (« Je l'impose »); the result does not say which piece acted.
- D1, design gate 2026-12-18, « Deux bornes de côté »: in `EnvironmentOptions` (`arenai_agent/src/train.h`)
  `initial_spawn_width`, `initial_spawn_height`, `final_spawn_width`, `final_spawn_height` and the four
  `curriculum_*` fields are replaced by `float min_spawn_side; float max_spawn_side;` (comment: spawn square side
  drawn uniformly in [min, max] each episode); CLI `--min_spawn_side` / `--max_spawn_side` replace
  `--initial_spawn_*`, `--final_spawn_*`, `--curriculum_*`; `train_main` draws the side with a local
  `std::mt19937 spawn_rng(1337)` and `std::uniform_real_distribution`; removed: `core/curriculum.h/.cpp`,
  `core/episode_shooting.h`, `TrainTankEnvironment::episode_shooting()`, `tests_curriculum/`, CSV `p_bin_*`; CSV
  `side` kept.
- D2, behaviour gate 2026-12-18: defaults `--min_spawn_side` 500, `--max_spawn_side` 1000, provisional until a
  game match validates a run.
- D3, 2026-12-18: run 581 (16 tanks) stopped at 112 k by the developer, rule « si rien de concluant on arrête le run »
  read on save_4 (no hit at sides 550 and 1000, against 0.031 / 0.016 hits per tank-episode at save_0); default
  `--nb_tanks` 32, the game's maximum, on the same sides, no curriculum (« tu mets par défaut trente deux tanks pour
  le nouveau train »). Archive: 581's `probes/hit_signal.md`.
- T, training gate 2026-12-18: run 581, code `965f9d26`, agent options as 580; hypothesis: the game's far nearest
  enemy made frequent trains S1 and S4; reference 570 save_36 in game match (rule T-A), 580's curves as indicators only
  (sides differ); stopping point save_72 (1.94 M index, 31 M tank-steps = 570 save_36's), intermediate saves judged if
  the developer picks them; no early stop; cost ≈ 28–32 h at 60–70 k index/h (bench of 2026-10-29, old network: to
  confirm on the first hour). The developer launches it.
- Binding from the parent plan: no network change, no supervision, no fire cost, 570 is the base's reference; the
  standing refusals of `docs/decisions.md`.

## Open

| piece | gate | options |
|---|---|---|
| the 32-tank run's gate | training | stopping point and early reading: T's (save_72, no early stop), or a rule read on the hit signal at save_1–4 as for 581 |

## Steps left

The code is in the tree: `arenai_agent_train` defaults to 32 tanks, side $\sim \mathcal{U}[500, 1000]$, no
curriculum; row 2026-12-18 of `docs/decisions.md`.

1. **→** The 32-tank run, launched by the developer: `./build/arenai_agent/arenai_agent_train --output_folder
   outputs/train_582_ppo_liquid --resources_folder resources --cuda ppo_liquid`; archive folder by `run_identity.py`
   while it runs; hit signal per tank-episode at save_0–1 against 581's and 580's (`hit_signal.md`).
2. T-A on the saves the developer picks; game match, then the developer plays; label in
   `.claude/knowledge/game_labels.md`; parent plan's R2 updated.

## Tests

Written before any code.

- **Training sanity**: read only, no early stop (gate T). 566 lost ≈ 80 k to the absent curriculum: a slow start is
  expected. At 16 tanks an index unit carries half of a 32-tank one's samples: compare in index × tanks.
- **T-A, the verdict** (parent plan's T2): save_72 against 570 save_36, `game-match`, 16 tanks, sides 1000 and 500, 8 matches,
  seeds 0–7, beyond both match-to-match sds: tanks without a hit under 0.82 ± 0.08, kills / tank above 0.07 ± 0.07,
  living tanks dry at 30 s under 0.40 ± 0.10, shells into the void under 0.58 ± 0.11 (side 1000, `void_fire.py`),
  flank turn (`flank_turn.py`) and yaw error near a target (`match_gun_reading.py`, 1.8–2.1°) better than 570 s36's.
- **Per symptom**: S1 hits at 150–250 m, S3 flank turn, S4 void and shape fire, each read apart, so a partial result
  says which situation's frequency mattered.
- **Label check**: every reading ranks 570 save_36 (« que de près ») and 575 save_41 (« désastreux ») as the developer
  did.
