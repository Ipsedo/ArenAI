# 588 save_5 against 582 save_5 — game match of the born-laid rule

2026-12-21 18:32–18:36, run 588 save_5 (135 k) and run 582 save_5 (135 k), binary
`build/arenai_agent/arenai_agent_match` built 10:26 (tree of `68a4918a`; against both runs' code
the diff is training and probe code only — `train_environment.cpp`, `aim_error`, `lay_offset`,
probe sources — no network, observation or game code), game rules, deterministic agent, 16 tanks,
idle player, sides 1000 and 500, 8 matches each, seeds 0–7. GPU shared with run 588's training;
51–66 s per side of 8 matches (every match ends `all_dry` within 22 s).

Rule (`docs/decisions.md`, 2026-12-21): the game match decides on tanks without a hit and living
tanks dry at 10 s. A gap counts beyond the match-to-match sd of both columns. One training seed
per run.

| mean ± sd over 8 matches | 588 s5, side 1000 | 582 s5, side 1000 | 588 s5, side 500 | 582 s5, side 500 | better |
|---|---|---|---|---|---|
| living tanks dry at 10 s | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 (7) | 1.00 ± 0.00 | ↓ |
| tanks without a hit | **0.98 ± 0.03** | 0.99 ± 0.02 | **0.88 ± 0.07** | 0.95 ± 0.06 | ↓ |
| hits per tank | **0.09 ± 0.20** | 0.01 ± 0.02 | **1.05 ± 0.68** | 0.06 ± 0.09 | ↑ |
| kills per tank | **0.01 ± 0.02** | 0.00 | **0.07 ± 0.06** | 0.00 | ↑ |
| hit per shell | **0.01 ± 0.02** | 0.00 | **0.08 ± 0.05** | 0.01 ± 0.01 | ↑ |
| shells fired per tank | 10.2 ± 0.4 | 10.0 ± 0.0 | 12.0 ± 1.3 | 10.1 ± 0.2 | none |
| living time spent dry | **0.86 ± 0.04** | 0.91 ± 0.00 | **0.85 ± 0.09** | 0.91 ± 0.00 | ↓ |
| match duration (s), all ending `all_dry` | 15.2 ± 4.4 | 21.7 ± 0.0 | 17.9 ± 5.3 | 21.8 ± 0.1 | none |
| armed time within 5° of a target | **0.24 ± 0.06** | 0.21 ± 0.04 | **0.34 ± 0.06** | 0.15 ± 0.04 | ↑ |
| impacts on the player | 0 | 0 | 0 | 0 | ↑ |
| gun elevation, dry (°, median) | 2.4 ± 0.8 | 17.3 ± 6.0 | 2.3 ± 0.9 | 23.3 ± 4.9 | none |

Worse or not better than the reference, first:
- Dry at 10 s: every living tank of both checkpoints, at both sides. Both fire their 10 shells at
  once; every match is over, all dry, within 22 s. The player is never hit.
- Tanks without a hit: no gap beyond the match sd — 0.98 against 0.99 at side 1000, 0.88 against
  0.95 at side 500 (gap 0.07, sd 0.07 and 0.06).

Verdict by the rule: not carried in game at save_5. On its two criteria 588 save_5 does not
separate from 582 save_5.

Beyond the rule's criteria, at side 500 only: hits per tank 1.05 against 0.06 and armed time
within 5° of a target 0.34 against 0.15, both beyond the match sd; at side 1000 neither separates
(hits 0.09 ± 0.20 against 0.01 ± 0.02). The probe's gap at side 1000 under train rules (32 tanks,
stochastic, 2 shells refunded per hit: 0.26 against 0.02 hits per tank-episode,
`../probes/saves_3_5_built.md`) is not found in game at 16 tanks.

Prediction of the game verdict: both unplayable as opponents — reserve emptied within seconds,
player never hit; 588 save_5 hits other tanks at side 500, 582 save_5 does not.

Labels check: no labelled checkpoint among the two; nothing to rank against `game_labels.md`.

Exports: `outputs/train_{588,582}_ppo_liquid/matches/save_5_side{1000,500}_*.csv`.
