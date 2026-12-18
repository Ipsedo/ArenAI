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

## Decided

- The developer keeps idea A for its own plan (2026-12-18, `0b7f910d`).
- Binding from the parent plan: no network change, no supervision, no fire cost, 570 is the base's reference; the
  standing refusals of `docs/decisions.md`.

## Open

| piece | gate | options |
|---|---|---|
| F1 — tanks in training | formulation | 16 (the match's agents) · 17 (16 + the player's slot, all learners) |
| F2 — spawn side law | formulation | $\mathcal{U}[500, 1000]$, CLI only · $\{500, 1000\}$ at ½ each, a spawn rule in `arenai_agent` · the match's 1000 only |
| F3 — the spawn curriculum | formulation | none, one bin (A as stated) · kept on [500, 1000] |
| F4 — episode length | formulation | 180 s kept (A as stated) · the game's 300 s |
| C1 — confound | confound, no button | A changes count, sides and curriculum at once (decor follows); its result does not say which piece acted. Isolating alternative: one piece per training — each already tried alone, none on today's base. Proceeds only if the developer types that they impose the three together |
| B1 — base commit | training | today's code (580's: episode cut, worse than 570 on every criterion at s5 / s7 / s11, cut vs seed undecided) · 579's (without the cut) |
| T — the training | training | hypothesis, single variable, reference, decision rule, stopping point, cost: below, to validate |

## Steps left

1. **→** Premise check, before any training (launch gate if over 1 min): A's premise is that the three situations
   are frequent in the game and rare in training. Measured in training only: flank-only under 60 m 0.6–2.5 % of
   decisions (570 s36, 571 s24, 580 s11). Read the same share, the nearest enemy beyond 100 m and a shape in the gun's
   view, on 570 save_36 in matches at 16 tanks sides 500 / 1000 (`arenai_agent_match` exports), against the same
   checkpoint under training rules. Prediction if A holds: each share at least 2× higher in the match; if not,
   A's mechanism is refuted for that symptom, said plainly before F1–F4.
2. F1–F4, C1, B1 through their gates; agent `archivist` on each option before it is put.
3. If F2 or F3 needs code: design gate if shared, code in `arenai_agent`, tests, `final-check`, smoke run in the
   scratchpad; `docs/USAGE.md` (defaults) and a `docs/decisions.md` row per validated piece in the same commit.
4. Training gate T; the developer launches the training (binary and command handed over).
5. T-A on the saves the developer picks; game match, then the developer plays; label in
   `.claude/knowledge/game_labels.md`; parent plan's R2 updated.

## Tests

Written before any code.

- **Premise** (step 1): situation shares, match vs training rules, same checkpoint; ≥ 2× in the match per situation
  supports A for that symptom.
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
