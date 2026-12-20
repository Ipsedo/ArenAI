# train_586 save_8 — probe, sides 290 and 425

| | |
|---|---|
| save | 586 save_8, index 216 k |
| reference | 584 save_6 (162 k, 584's last save: no equal index) and 586 save_6 |
| binary | `build/arenai_agent/arenai_agent_probe`, same as the save_4–6 probes (`2b43e645` tree), `--force` |
| settings | sides 290 and 425, 4 episodes each, stochastic, CUDA, economy 10 / 3 per hit / cap 30, GPU shared with the training of 586 |

Mean ± sd over episodes; (x) = (586 s8 − ref) / se.

| side 290 | 586 s8 | 584 s6 | 586 s6 |
|---|---|---|---|
| armed p_fire off axis ≥ 20° ↓ | **0.44** | 0.67 (−5.0) | 0.48 (−1.4) |
| armed p_fire aligned < 5° & < 40 m ↑ | 0.83 | **0.91** (−2.5) | 0.81 (+0.9) |
| first empty reserve, median s ↑ | **8.9** | 4.1 (+7.5) | 7.9 (+0.6) |
| tank-episodes that empty ↓ | **0.56** | 0.71 (−3.2) | 0.63 (−1.5) |
| shells fired per tank by 1 s ↓ | **3.4** | 3.9 (−2.8) | 3.5 (−0.3) |
| shells fired per tank by 3 s ↓ | **10.3** | 10.9 (−1.2) | 10.2 (+0.2) |
| shells fired per tank, whole episode | 32.8 | 17.0 | 29.7 |
| hit / shell ↑ | **0.330** | 0.288 (+2.2) | 0.319 (+1.1) |
| episode length s | 33.3 | 9.8 | 26.3 |

| side 425 | 586 s8 | 584 s6 | 586 s6 |
|---|---|---|---|
| armed p_fire off axis ≥ 20° ↓ | **0.42** | 0.53 (−1.7) | 0.45 (−2.3) |
| first empty reserve, median s ↑ | **3.8** | 3.5 (+0.5) | 3.6 (+0.9) |
| tank-episodes that empty ↓ | **0.82** | 0.84 (−0.5) | 0.89 (−1.9) |
| shells fired per tank by 3 s ↓ | **9.7** | 10.3 (−1.7) | 9.9 (−1.2) |
| hit / shell ↑ | **0.267** | 0.247 (+1.1) | 0.225 (+2.3) |

Heads: canon σ median 0.27 / 0.29 (290 / 425), none at the cap; deterministic trigger
(p > 0.5) aligned 0.76, off axis 0.36 at 290.

## Decision rule of the plan (side 290)

- Off axis 0.44 ≤ 0.48, aligned 0.83 ≥ 0.75, first empty 8.9 s ≥ 8 s: the three "works" cells
  hold; emptied 0.56 sits between 0.50 and 0.70. By the letter of the rule: works.
- At side 425, first empty 3.8 s ≤ 5 s: a "fails" cell holds there.

## Reading

- Trigger: off-axis p_fire decreases save over save (0.50 / 0.48 / 0.44 at s5 / s6 / s8, side
  290) with aligned flat at 0.80–0.84; selectivity ratio 1.92 at both sides.
- Reserve: the opening salvo is unchanged (10.3 shells by 3 s at 290, 9.7 at 425, a full
  reserve of 10). The later first empty reserve comes from refill: 32.8 shells fired per tank over
  the episode at 290, hit/shell 0.330 × 3 = 0.99 shell back per shell fired — the policy as a
  whole repays itself at 290. The plan's watched signal (overall hit/shell crossing 1/3) is
  reached at 290; at 425 (0.267 × 3 = 0.80) it is not, and the reserve empties at 3.8 s.
- Under the game economy (2 per hit) the same accuracy returns 0.66 shell per shell at 290: the
  rule's pass does not carry over to the game by construction; only a game match reads it.

## Established vs noise

- Established: off-axis trigger below 584 s6 at 290 (−5.0 se); opening salvo not reduced
  (−1.2 se at 3 s); first empty later at 290 through refill at hit/shell ≈ 1/3, not restraint.
- Confounded: 584 has no save at 216 k; the comparison spans 54 k of index.

## Next

- Game match 586 s8 against 584 s6 under the game rules, sides 1000 / 500.
