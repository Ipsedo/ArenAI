# Income B, potential, or both for the flank turn, replayed on 570 (2026-12-16)

Asked by the developer: « creuser l'idée B, creuser le potential reward, et voir si les deux sont nécessaires ensemble
ou si l'un des deux suffit ». Instrument `.claude/skills/rl-hypothesis/scripts/flank_turn_income_vs_potential_replay.py`
(34 s, no launch), exports side 500 saves 9 / 19 / 36, cells and rule of `flank_turn_hit_pay_redistribution.md`;
critic-free λ-return.

**Neither suffices and both together do no better: every weight that credits the flank turn at the three saves takes
the aligned shot's credit at save_9 below +2 se. The potential is the better of the two: the turn passes from c ≈ 7,
the aligned shot stays credited at save_36 (+2.9 se) and falls at save_9 (+2.8 → +1.3). The aligned shot's credit is
diluted toward 0 (fire 20° off stays within ±0.9), not turned negative.**

Added to the run's reward: $b\,\Phi_{t+1} + c\,(\gamma\Phi_{t+1}(1 - \text{end}) - \Phi_t)$, $\Phi$ the nearest-enemy
real-trajectory potential of `flank_turn_trajectory_potential.md`; B also in its archived flat form
$-b\,|y_{t+1}| / 180$. Grid $b$ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1, 3}, $c$ ∈ {0, 3, 5, 7, 10}.

| reward | turn 0–60 held, s36 | turn 0–60, s19 | aligned < 100 m, s9 | s19 | s36 |
|---|---|---|---|---|---|
| run | −0.4 | −1.3 | **+2.8** | **+0.7** | +3.8 |
| potential c 5 | +1.9 | +3.0 | +1.7 | +0.9 | +3.5 |
| potential c 7 | +2.4 | +3.8 | +1.3 | +0.9 | +2.9 |
| potential c 10 | **+2.8** | +4.4 | +0.8 | +0.8 | +2.2 |
| B trajectory b 0.3 | +1.0 | +3.0 | +1.2 | −0.5 | +2.4 |
| B trajectory b 1 | +1.4 | +4.3 | −0.1 | −1.3 | +0.3 |
| B flat b 0.3 | +1.1 | +3.4 | +1.4 | +0.5 | +3.3 |
| B flat b 1 | +1.5 | **+4.6** | +0.0 | +0.0 | +0.9 |
| B trajectory 0.3 + potential 5 | +2.1 | +4.7 | +0.6 | −0.3 | +1.8 |

Verdicts: turn passes for c ≥ 7 with b ≤ 1, c 10 with b 3, c 5 with b 0.1–1; B alone never passes the turn (save_36 0–60 at most
+1.8); the aligned shot is kept for c ≤ 3 with b ≤ 0.03 and for flat B b ≤ 0.1; no cell of the grid passes both. The
corrected fine lay one step passes only at b 1, c 10.
