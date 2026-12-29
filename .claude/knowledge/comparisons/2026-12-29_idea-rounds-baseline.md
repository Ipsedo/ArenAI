# Idea rounds of 2026-12-15 to 2026-12-28, counted once

2026-12-29, counted by agent `archivist` at `5c574b6d` from the round notes, `docs/decisions.md`, `game_labels.md`, the
run folders and the commit messages of the window. No launch. The reference of `rl-hypothesis/scripts/idea_rounds.py`,
which counts the rounds noted from 2026-12-29 on: the seven `*_ideas-*.md` notes of this window carry no candidate
table and are counted here, not by the script.

## Verdict

**21 design or remedy rounds → at least 84 candidates → at least 24 standing → 17 picked → 11 levers trained → 0
validated by a game match.** 14 of the 21 opened with no cause established (6 with one, 1 not established); 9 ended
with no idea kept. Beside them, 5 rounds of rival causes, at least 31 candidates, 3 established.

| | design rounds | of which with a written record of their own | first reconstruction (`2c52abcf`, `369dedec`) |
|---|---|---|---|
| rounds | 21 | 17 | 16 |
| candidates | ≥ 84 | 74 | about 65 |
| standing after the round's sorting | ≥ 24 | 19 | — |
| picked | 17 (14 for a training, 3 for a measurement) | 12 | — |
| levers trained | 11 | 6 | 6 |
| validated by a game match | 0 | 0 | 0 |
| opened with no cause established | 14 | 12 | 7 |
| ended with no idea kept | 9 | 9 | 9 |

The first reconstruction's list of rounds is in no written source; its 16 rounds and 6 levers match the rounds with a
record of their own (17 and 6), its 7 rounds without a cause do not.

## The rounds

`K` = `.claude/knowledge`, `D` = `docs/decisions.md`, `R<n>` = the folder of run n under `K/runs/`. Standing is read at
the end of the round's sorting, before any training. (i) = inferred, n.e. = not established.

| # | date | source | piece or symptom | kind | cand. | standing | picked | trained | validated | cause before | no idea kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 12-16 | `R570/probes/save_36_reward_ideas.md`, `D` 12-16 | whole reward | designs | 2 | 0 | 1 (muzzle shot) | — | — | no | yes |
| 2 | 12-16 | `K/comparisons/2026-12-16_game-symptoms-common-cause.md` | one cause common to the four game symptoms | causes | 2 | 0 | — | — | — | — | yes |
| 3 | 12-16 | same note, `R570/probes/dense_candidates_replay.md` | dense reward, round 1 | designs | 5 | 0 | 0 | — | — | no | yes |
| 4 | 12-16 | `R570/probes/dense_round2_replay.md` | dense reward, round 2 | designs | 5 | 0 | 0 | — | — | no | yes |
| 5 | 12-16 | same note § round 3, `D` 12-16 | gun laying, flank turn, reserve | remedies | 11 | 3 | 2 (hit pay handed back, decor) | 576, 577 (decor) | no | no | no |
| 6 | 12-17 | `K/comparisons/2026-12-17_code-audit-leads.md`, `D` 12-17 | game symptoms, code audit | causes | 15 | 2 established | 2 fixes | 579, 580 | no | — | no |
| 7 | 12-18 | 12-16 note § Round 4, `D` 12-18 | four symptoms | designs | 5 | 1 | 1 (training in the game's world) | 581, 582 | no | no | no |
| 8 | 12-19 | `R582/probes/approach_fire_blocked.md`, `D` 12-19 | no approach at the game's sides | remedies | 2 | 1 | 1 (distance potential) | 583 | no | no | no |
| 9 | 12-19 | `K/comparisons/2026-12-19_game-sides-start-signal.md`, `D` 12-19 | reaching the game's sides | designs | 6 | 3 (i) | 3 (one trained, as peeked bins) | 584 (i) | no | yes (i) | no |
| 10 | 12-19 | `R584/probes/save_5.md`, `D` 12-19 | emptied reserve | remedies | 4 | 2 | 1 (dry = death) | 585 | no | no | no |
| 11 | 12-20 | `R585/probes/save_9_economy_gates.md`, `D` 12-20 | emptied reserve, economy | remedies | 4 (i) | 1 | 1 (3 shells per hit) | 586 | no | no | no |
| 12 | 12-20 | `D` 12-20 (critic λ) | shell price lost in the critic's targets | designs | 3 (i) | 1 | 1 | 587 | no | yes | no |
| 13 | 12-21 | `D` 12-21 | no start at the game's sides | designs | n.e. (≥ 1) | ≥ 1 | 1 (born laid) | 588 | no | n.e. | no |
| 14 | 12-22 | `D` 12-22 | emptied reserve | remedies | n.e. (≥ 2) | ≥ 2 | 2 (fire button at rest, unequal reserves) | 589 (both) | no | no (i) | no |
| 15 | 12-22 | `R588/probes/save_5_candidate_checks.md` | no turn to an off-view enemy | designs | 5 | 0 | 0 | — | — | yes | yes |
| 16 | 12-23 | `R588/probes/save_5_turret_signal_apart.md`, `D` 12-23 | the turret's learning signal | designs | 3 | 0 | 0 | — | — | yes | yes |
| 17 | 12-23 | `K/comparisons/2026-12-23_ideas-teaching-outside-network.md` | teaching outside the network | designs | 4 | 0 | 0 | — | — | no | yes |
| 18 | 12-23 | `K/comparisons/2026-12-23_ideas-trigger.md` | the trigger | designs | 3 | 0 | 1 (hidden draw, for a probe) | — | — | yes | yes |
| 19 | 12-24 | `K/comparisons/2026-12-24_ideas-formulation.md` | whole formulation | designs | 4 | 4 | 0 | — | — | no | no |
| 20 | 12-24 | runs 590, 591, `D` 12-25 | what separates 580 from 588 on the reserve | causes | 2 | 1 established | — | 590, 591 (diagnostics) | — | — | no |
| 21 | 12-25 | `K/comparisons/2026-12-25_opening-fire-and-trigger-push.md` | why a run learns to hold its fire | causes | 3 (i) | 0 | — | — | — | — | yes |
| 22 | 12-26 | `K/comparisons/2026-12-26_ideas-reserve.md` | emptied reserve | designs | 3 | 2 | 1 (sight draw, for a probe) | — | — | no (i) | no |
| 23 | 12-26 | `K/comparisons/2026-12-26_ideas-whole-solution.md` | whole solution | designs | 3 | 0 | 0 | — | — | no | yes |
| 24 | 12-27 | `K/comparisons/2026-12-27_ideas-whole-recipe.md`, `D` 12-27 | whole recipe | designs | 5 | 3 | 1 (shortened future) | idle_duel_005–007 | no | no | no |
| 25 | 12-28 | `K/comparisons/2026-12-28_ideas-trigger-waits.md` | how the fire probability is read and updated | designs | 4 | 0 | 0 | — | — | yes, void the same day | yes |
| 26 | 12-28 | `K/comparisons/2026-12-28_trigger-cause-retested.md` | the idle duel's trigger does not wait | causes | 9 | 1 established | — | idle_duel_008–013 (cause tests) | — | — | no |

The 11 levers trained: decor, training in the game's world, distance potential, peeked bins, dry = death, 3 shells per
hit, critic λ, born-laid guns, fire button at rest, unequal reserves, shortened future. `game_labels.md` has no row
after 2026-12-15.

## Calls made in the count

- A round is one occasion on which candidates were put forward and sorted: the 12-16 note holds four (2, 3, 5, 7).
- Rival-cause rounds are counted when they have a note of their own or were decided by a training; the cause searches
  inside run notes (2 or 3 leads each) are not, and were not searched exhaustively.
- Picked includes the picks for a measurement only (rounds 5, 18, 22) and one pick of a candidate not standing (1).
- No idea kept: nothing standing and nothing picked once the round's own tests were done.
- « No cause » in rounds 10, 14 and 22: a reading existed, the chain was not closed. Round 25 opened on the cause
  archived on 12-27, voided by its retest the same day.
- The developer's own levers are not candidates: the aim potential of 576 / 577, the cost on the missed shell (12-23).

## Not established

- The candidates of rounds 13 and 14, known by their `D` rows only; two of the five designs of round 15.
- Which 16 rounds and which 6 levers the first reconstruction counted.
