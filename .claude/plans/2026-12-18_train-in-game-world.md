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

Fact for the plan: the continuous variant needs no code: `--nb_tanks 16 --initial_spawn_width 500
--initial_spawn_height 500 --final_spawn_width 1000 --final_spawn_height 1000 --curriculum_bins 1` gives one bin, open
from the start (`frontier_plateaued` is false with one bin), side $\sim \mathcal{U}[500, 1000]$.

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
- D2, behaviour gate 2026-12-18: defaults `--nb_tanks` 16, `--min_spawn_side` 500, `--max_spawn_side` 1000,
  provisional until a game match validates the run.
- Binding from the parent plan: no network change, no supervision, no fire cost, 570 is the base's reference; the
  standing refusals of `docs/decisions.md`.

## Open

| piece | gate | options |
|---|---|---|
| T — the training | training | hypothesis: A's frequency of far nearest enemies (5–10× beyond 150 m) makes S1 and S4 trained; reference 570 save_36 (game) and 580 (training curves at equal index); decision rule T-A; stopping point; cost at 16 tanks (half the env samples per step) |

## Steps left

1. **→** Code in `arenai_agent`: remove `LearningProgressCurriculum` (`core/curriculum.h/.cpp`, its tests, `train.cpp`,
   `main.cpp`, `train.h`) as D1 says, defaults as D2; tests, `final-check`, smoke run in the scratchpad;
   `docs/USAGE.md`, `docs/ARCHITECTURE.md`, a `docs/decisions.md` row (curriculum removed; 16 tanks; sides) in the same
   commit.
2. Training gate T; the developer launches the training (binary and command handed over).
3. T-A on the saves the developer picks; game match, then the developer plays; label in
   `.claude/knowledge/game_labels.md`; parent plan's R2 updated.

## Tests

Written before any code.

- **Training sanity**: hit/shell rising by 100–150 k; early stop if `fire` < 0.05 shots / s with `hit` not rising
  (parent plan's T2 rule). 566 lost ≈ 80 k to the absent curriculum: a slow start is expected, a flat one is not.
- **T-A, the verdict** (parent plan's T2): against 570 save_36, `game-match`, 16 tanks, sides 1000 and 500, 8 matches,
  seeds 0–7, beyond both match-to-match sds: tanks without a hit under 0.82 ± 0.08, kills / tank above 0.07 ± 0.07,
  living tanks dry at 30 s under 0.40 ± 0.10, shells into the void under 0.58 ± 0.11 (side 1000, `void_fire.py`),
  flank turn (`flank_turn.py`) and yaw error near a target (`match_gun_reading.py`, 1.8–2.1°) better than 570 s36's.
- **Per symptom**: S1 hits at 150–250 m, S3 flank turn, S4 void and shape fire, each read apart, so a partial result
  says which situation's frequency mattered.
- **Label check**: every reading ranks 570 save_36 (« que de près ») and 575 save_41 (« désastreux ») as the developer
  did.
