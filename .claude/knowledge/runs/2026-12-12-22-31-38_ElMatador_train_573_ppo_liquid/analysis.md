# train_573_ppo_liquid — CSV reading at 458 k (save_16)

- Agent ppo_liquid, launched 2026-12-12 22:31, running; last row 2026-12-13 11:53, index 458 k; 34.3 k decisions/h (1.10 M tank-steps/h).
- Effective commit `60b3885b` (high confidence: clean tree, binary built 22:31:37 after the commit, config.json = defaults with $\gamma$ 0.998).

## What this run tests
Option B: a fifth continuous action $o$ (turret heading jump carried by a heading lead, cubic response), `208829f2` + `60b3885b`; CSV column `alpha_canon_o`.
Reference 571 (`b38d906d`, $\gamma$ 0.998). Only other code change vs 571: none effective ($\gamma$ default 0.9995 reverted to 0.998 by `4e049d75`). Single variable.
Protocol (571 `matches/save_48_dump_root_cause.md` §B6): game match at save_48; share of nearest enemies < 150 m beyond 40° (571: 58 %) down ≥ 10 points AND hit per shell not degraded ⟹ B kept.

## CSV reading
- Bin 1 at 163 k (571 261 k, 570 164 k), bin 2 at 436 k (571 583 k, 570 352 k).
- Index 400–460 k, side ≈ 350–400 (equal frontier state 1 → 2 for 571 / 573):

| | 570 | 571 | 573 |
|---|---|---|---|
| hit ↑ | 0.334 | 0.368 | **0.383** |
| kill/ep ↑ | 14.2 | **19.4** | 18.6 |
| miss (m) ↓ | 24.8 | 25.1 | **22.7** |
| fire (shots/s) | 0.71 | 0.92 | 0.40 |
| ep (s) | 49 | 40 | 86 |
| Hc | −0.39 | −0.70 | −0.29 |
| skip ↓ | 0.06 | 0.25 | **0.03** |

- Index 150–250 k: hit 0.323 vs 0.302 (571) / 0.331 (570), kill/ep 14.5 vs 13.2 / 13.7.
- All seven $\alpha$ at the floor 1e-4 since ≈ 160–180 k (including canon_o); no off-floor event.
- Fire halved and episodes doubled from ≈ 330 k (lineage pattern, reached earlier than 571 at equal index).
- No KL regime (skip ≤ 0.036 vs 571 0.24 at 345 k+), no entropy collapse (Hc min −0.41 at 421 k).

## Diagnosis
- Established (train rules): the fifth action does not slow learning — curriculum ahead of 571 (bin 1 −98 k, bin 2 −147 k), train hit / kill ≥ 571 at equal index; optimisation calmer than 571 (no KL wave).
- Within noise: hit 0.383 vs 0.368, miss −2.4 m (one seed each).
- Undecided: whether $o$ turns the gun to off-field enemies (the hypothesis) — invisible in the CSV; the decision rule needs the save_48 game match (≈ 1297 k, ≈ 2026-12-14 12:30 at current throughput).

## Markers
- Bin 3 opening (571 885 k, 570 617 k); $\alpha$ canon_o leaving the floor; KL wave at 571's 345 k / 884 k.
- Optional early indicator: probe of save_16 on the turn toward the nearest enemy beyond 40° (G7), not a verdict.
