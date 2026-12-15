# Run 575, save_11 — game match vs 574 save_11 (decision save of the 2026-12-14 protocol)

| | |
|---|---|
| save | save_11, index ≈ 297 k; reference 574 save_11 (equal index) |
| binary | `build/arenai_agent/arenai_agent_match` built 2026-12-14 18:28 (same build as the probe; inference diff vs the run = reward only) |
| setup | game rules, deterministic agent, 16 tanks + idle player, sides 500 and 1000, 8 matches each, seeds 0–7, GPU shared with training 575; 07:20–07:41 (2026-12-15) |

Mean ± sd over matches; bold = better beyond both sds.

| criterion | 575 s11, side 500 | 574 s11, side 500 | 575 s11, side 1000 | 574 s11, side 1000 |
|---|---|---|---|---|
| armed time within 5° of a target ↑ | 0.08 ± 0.04 | **0.19** ± 0.05 | 0.05 ± 0.04 | **0.17** ± 0.11 |
| living tanks dry at 10 s ↓ | 0.40 ± 0.05 | **0.22** ± 0.13 | 0.37 ± 0.10 | 0.28 ± 0.18 |
| living tanks dry at 30 s ↓ | 0.65 ± 0.09 | **0.33** ± 0.14 | 0.50 ± 0.10 | 0.43 ± 0.17 |
| living tanks dry at 60 s ↓ | 0.82 ± 0.08 | **0.41** ± 0.14 | 0.69 ± 0.11 | **0.45** ± 0.17 |
| impacts on the idle player ↑ | 7.3 ± 7.8, killed 4 / 8 | 0 | 7.5 ± 8.3, killed 4 / 8 | 0 |
| player impact distance, median (m) | 29 ± 9, none beyond 100 m | — | 40 ± 29, none beyond 100 m | — |
| hits / tank ↑ | 3.14 ± 0.73 | **4.40** ± 0.75 | 0.88 ± 0.63 | 0.94 ± 0.63 |
| kills / tank ↑ | 0.27 ± 0.09 | 0.35 ± 0.05 | 0.06 ± 0.05 | 0.07 ± 0.07 |
| hit / shell ↑ | 0.22 ± 0.03 | **0.33** ± 0.04 | 0.07 ± 0.05 | 0.11 ± 0.06 |
| armed gun under −5° ↓ | 0.65 ± 0.17 | **0.06** ± 0.06 | 0.75 ± 0.10 | **0.06** ± 0.09 |
| armed gun elevation, median (°) | −21.5 ± 15.8 | +3.1 ± 1.5 | −21.2 ± 8.7 | +2.7 ± 1.7 |
| one-direction share of turret commands | 0.63 ± 0.04 | 0.60 ± 0.04 | 0.65 ± 0.05 | 0.57 ± 0.02 |

- Worse than 574 save_11: more living tanks dry at 10, 30 and 60 s (side 500), less armed time on a target, fewer
  hits per shell and per tank (side 500), and the gun held low: among all living tanks the share under −5° goes
  0.13 → 0.46 from the first 2 s to 60–300 s (side 500; 574: 0.04 → 0.06), 0.49 of tank-matches reach −15° (574
  0.07); armed tanks with the gun low fire on 0.009 of their seconds against 0.075 with the gun up.
- Better: the idle player is hit in 4 matches of 8 on each side (574: never), always from under 100 m.
- Within both sds: kills / tank, every side-1000 combat line.
- Protocol of 2026-12-14: not confirmed (dry at 30 s is higher, not lower); not refuted by its letter (impacts
  on the idle player moved off zero). By the instrument's rule, more tanks dry at 10 s and 30 s than the reference
  is worse on « reste dangereux ».
- Prediction of the game verdict: « canon bas » and a reserve emptied sooner than 574 save_11, with a player
  that gets hit at close range.
- Labels: none on 574 or 575; nothing to rank against.
- Scope: one seed, three changes confounded (G5 imposed). Save_15: `save_15.md`.
