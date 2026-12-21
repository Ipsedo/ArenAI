# 588 save_8 against 588 save_5 — game match past the rule's stop

2026-12-21 21:28–21:30, run 588 save_8 (216 k), binary `build/arenai_agent/arenai_agent_match`
built 10:26 (tree of `68a4918a`; against the run's code the diff is training and probe code only,
no network, observation or game code), game rules, deterministic agent, 16 tanks, idle player,
sides 1000 and 500, 8 matches each, seeds 0–7. GPU shared with run 588's training; 45 and 52 s per
side of 8 matches (every match ends `all_dry` within 22 s). Reference: 588 save_5 (135 k) and 582
save_5, same binary, sides, seeds and match count (`save_5.md`).

Asked by the developer after the rule's stop at save_5, on the premise that the run needs more
training. In the CSV, under the run's own born-laid spawn, hit went 0.241 ± 0.019 (150–165 k) →
0.271 ± 0.007 (210–223 k) and kill/ep 6.79 → 8.14 after a plateau from 90 to 165 k; dry 0.59–0.62
throughout.

| mean ± sd over 8 matches | 588 s8, side 1000 | 588 s5, side 1000 | 588 s8, side 500 | 588 s5, side 500 | 582 s5, side 500 | better |
|---|---|---|---|---|---|---|
| living tanks dry at 10 s | 1.00 ± 0.00 (6) | 1.00 ± 0.00 | 1.00 ± 0.00 (7) | 1.00 ± 0.00 (7) | 1.00 ± 0.00 | ↓ |
| tanks without a hit | 0.98 ± 0.03 | 0.98 ± 0.03 | **0.83 ± 0.09** | 0.88 ± 0.07 | 0.95 ± 0.06 | ↓ |
| hits per tank | 0.02 ± 0.03 | **0.09 ± 0.20** | **1.50 ± 0.90** | 1.05 ± 0.68 | 0.06 ± 0.09 | ↑ |
| kills per tank | 0.00 | **0.01 ± 0.02** | **0.09 ± 0.07** | 0.07 ± 0.06 | 0.00 | ↑ |
| hit per shell | 0.00 | **0.01 ± 0.02** | **0.11 ± 0.05** | 0.08 ± 0.05 | 0.01 ± 0.01 | ↑ |
| shells fired per tank | 10.0 ± 0.1 | 10.2 ± 0.4 | 13.0 ± 1.8 | 12.0 ± 1.3 | 10.1 ± 0.2 | none |
| living time spent dry | **0.85 ± 0.06** | 0.86 ± 0.04 | **0.82 ± 0.08** | 0.85 ± 0.09 | 0.91 ± 0.00 | ↓ |
| match duration (s), all ending `all_dry` | 14.7 ± 5.4 | 15.2 ± 4.4 | 17.0 ± 5.6 | 17.9 ± 5.3 | 21.8 ± 0.1 | none |
| armed time within 5° of a target | 0.24 ± 0.10 | 0.24 ± 0.06 | **0.40 ± 0.06** | 0.34 ± 0.06 | 0.15 ± 0.04 | ↑ |
| impacts on the player | 0 | 0 | 0 | 0 | 0 | ↑ |
| turret commands in the majority direction | 0.68 ± 0.05 | 0.59 ± 0.02 | 0.63 ± 0.04 | 0.59 ± 0.02 | 0.61 ± 0.01 | none |

Worse or not better than save_5, first:
- Dry at 10 s: every living tank, at both sides, as at save_5. Every match is over, all dry,
  within 22 s; the player is never hit.
- Tanks without a hit: 0.98 at side 1000 for both saves; 0.83 against 0.88 at side 500, gap 0.05
  within the match sd (0.09 and 0.07).
- Side 1000: hits per tank 0.02 ± 0.03 against 0.09 ± 0.20, neither separates from zero.

Verdict: from 135 k to 216 k nothing moves in game on the rule's two criteria. At side 500 hits
per tank (1.50 against 1.05) and armed time within 5° of a target (0.40 against 0.34) rise within
the match sd. The CSV's rise from 165 k is not found in game. One training seed.

Only change beyond the sd: turret commands in the majority direction at side 1000, 0.68 against
0.59 (sd 0.05 and 0.02), the turret sweeps more one-way.

Prediction of the game verdict: unplayable as an opponent, as save_5 — reserve emptied within
seconds, player never hit.

Labels check: no labelled checkpoint among the three; nothing to rank against `game_labels.md`.

Exports: `outputs/train_588_ppo_liquid/matches/save_8_side{1000,500}_*.csv`.
