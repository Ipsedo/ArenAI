# 588 save_11 against 588 save_8 and save_5 — game trajectory on three saves

2026-12-22 01:33–01:35, run 588 save_11 (297 k), binary `build/arenai_agent/arenai_agent_match`
built 2026-12-21 10:26 (tree of `68a4918a`; against the run's code the diff is training and probe
code only, no network, observation or game code), game rules, deterministic agent, 16 tanks, idle
player, sides 1000 and 500, 8 matches each, seeds 0–7. GPU shared with run 588's training; 48 and
59 s per side of 8 matches (every match ends `all_dry`). Reference: 588 save_8 (216 k) and save_5
(135 k), same binary, sides, seeds and match count (`save_8.md`, `save_5.md`).

In the CSV, under the run's own born-laid spawn, at index 309 k: hit 0.246 ± 0.014 (90–165 k),
0.262 ± 0.014 (165–225 k), 0.257 ± 0.016 (225–270 k), 0.269 ± 0.014 (270–309 k); kill/ep 7.3 /
7.7 / 7.2 / 7.5; dry 0.60 / 0.60 / 0.61 / 0.57; miss 44.9 / 42.6 / 41.5 / 40.1 m.

| mean ± sd over 8 matches | s11, side 1000 | s8, side 1000 | s5, side 1000 | s11, side 500 | s8, side 500 | s5, side 500 | better |
|---|---|---|---|---|---|---|---|
| living tanks dry at 10 s | 1.00 ± 0.00 | 1.00 ± 0.00 (6) | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 (7) | 1.00 ± 0.00 (7) | ↓ |
| tanks without a hit | 0.98 ± 0.03 | 0.98 ± 0.03 | 0.98 ± 0.03 | **0.83 ± 0.06** | **0.83 ± 0.09** | 0.88 ± 0.07 | ↓ |
| hits per tank | **0.14 ± 0.27** | 0.02 ± 0.03 | 0.09 ± 0.20 | **1.64 ± 1.20** | 1.50 ± 0.90 | 1.05 ± 0.68 | ↑ |
| kills per tank | 0.00 | 0.00 | **0.01 ± 0.02** | **0.09 ± 0.09** | **0.09 ± 0.07** | 0.07 ± 0.06 | ↑ |
| hit per shell | **0.01 ± 0.02** | 0.00 | **0.01 ± 0.02** | **0.11 ± 0.07** | **0.11 ± 0.05** | 0.08 ± 0.05 | ↑ |
| shells fired per tank | 10.3 ± 0.5 | 10.0 ± 0.1 | 10.2 ± 0.4 | 13.2 ± 2.3 | 13.0 ± 1.8 | 12.0 ± 1.3 | none |
| living time spent dry | 0.89 ± 0.03 | **0.85 ± 0.06** | 0.86 ± 0.04 | 0.85 ± 0.06 | **0.82 ± 0.08** | 0.85 ± 0.09 | ↓ |
| match duration (s), all ending `all_dry` | 18.3 ± 3.7 | 14.7 ± 5.4 | 15.2 ± 4.4 | 19.5 ± 3.8 | 17.0 ± 5.6 | 17.9 ± 5.3 | none |
| armed time within 5° of a target | **0.26 ± 0.10** | 0.24 ± 0.10 | 0.24 ± 0.06 | 0.39 ± 0.10 | **0.40 ± 0.06** | 0.34 ± 0.06 | ↑ |
| impacts on the player | 0 | 0 | 0 | 0 | 0 | 0 | ↑ |
| gun elevation, dry (°, median) | 8.2 ± 2.2 | 2.7 ± 0.5 | 2.4 ± 0.8 | 5.6 ± 3.3 | 1.7 ± 0.9 | 2.3 ± 0.9 | none |
| turret commands in the majority direction | 0.69 ± 0.04 | 0.68 ± 0.05 | 0.59 ± 0.02 | 0.65 ± 0.03 | 0.63 ± 0.04 | 0.59 ± 0.02 | none |

Worse or not better than save_8 and save_5, first:
- Dry at 10 s: every living tank, at both sides, at the three saves. Every match is over, all dry,
  within 25 s; the player is never hit.
- Tanks without a hit: 0.98 at side 1000 at the three saves; 0.83 / 0.83 / 0.88 at side 500, within
  the match sd.
- Living time spent dry at side 1000: 0.89 against 0.85 and 0.86, within the sd.

Verdict, trajectory on three saves (135 k, 216 k, 297 k): nothing moves in game on the rule's two
criteria. Side 500 hits per tank 1.05 → 1.50 → 1.64 and armed time within 5° 0.34 → 0.40 → 0.39,
each step within the match sd. One training seed.

Changes beyond the sd, outside the criteria: the dry gun rides higher (8.2° against 2.7° and 2.4°
at side 1000; 5.6° against 1.7° and 2.3° at side 500), and the armed gun too at side 1000 (1.8°
against 1.1° and 0.9°).

Prediction of the game verdict: unplayable as an opponent, as save_5 and save_8 — reserve emptied
within seconds, player never hit.

Labels check: no labelled checkpoint among the three; nothing to rank against `game_labels.md`.

Exports: `outputs/train_588_ppo_liquid/matches/save_11_side{1000,500}_*.csv`.
