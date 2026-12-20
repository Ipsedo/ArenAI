# 585 save_9 — forced restraint under the game rules (lead A, dry tanks as prey)

2026-12-20. `arenai_agent_match` at `e4023793` (`--hold_fire_seconds 5`): game economy, no refill,
dry tanks alive, match ends at all-dry or 300 s; a random half of the 16 tanks (per match, seed
0–15) has its trigger released until 5 s, then plays freely. 16 matches per side, GPU free,
6 min. Exports: `outputs/train_585_ppo_liquid/matches/save_9_side{290,500}_hold5_*`.
Return proxy per tank-match R = 0.49 · hits + kills − death (0.49 = mean pay of a hit, 584 s5).

Decision rule written before: A eligible iff held − free R > 0 by more than 2 se.

| per tank-match | side 290 free | side 290 held | side 500 free | side 500 held |
|---|---|---|---|---|
| shells fired before 5 s | 10.9 | 0 | 9.7 | 0 |
| hits (all after 5 s for held) | 0.66 | 0.44 | 0.06 | 0.13 |
| kills | 0.031 | 0.039 | 0 | 0.008 |
| deaths | 0.047 | 0.062 | 0.047 | 0.055 |
| R | 0.31 | 0.19 | −0.02 | 0.01 |

- held − free R, paired by match: side 290 −0.12 ± 0.13 se; side 500 +0.03 ± 0.08 se.
- Matches median 32 s (27–300); about one death per match: the late game is empty. A tank with
  10 shells at 5 s among dry enemies lands 0.44 (290) / 0.13 (500) hits and 0.04 / 0.01 kills.
- Verdict A: refuted for this policy — restraint until 5 s does not pay under the game rules;
  dry tanks are not prey at 585 s9's competence (hit/shell 0.10). The payoff depends on the
  killer's accuracy: it is not established for a policy that hits more.
