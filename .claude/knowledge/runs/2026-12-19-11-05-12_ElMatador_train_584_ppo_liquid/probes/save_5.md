# 584 save_5 (135k) — probe, side 290, 4 episodes, stochastic

2026-12-19 17:34, binary `856926bf` (no inference diff with run code `4254bcf3`), GPU shared with
run 584 training. Decision rule set before (2026-12-19, after s4): restraint starts if the 10th
shell (deaths censored, KM) is fired after 3 s or armed off-axis p_fire < 0.5; else the dump is
settled.

| side 290 | s1 | s4 | s5 | (s5 − s1)/se |
|---|---|---|---|---|
| 10th shell fired p50, deaths censored (s) | 2.4 | 2.2 | 2.3 | −0.7 |
| armed p_fire off axis (≥ 20°) | 0.62 | 0.63 | 0.69 | +1.4 |
| armed p_fire aligned (< 5°, < 40 m) | 0.71 | 0.90 | 0.90 | +11.3 |
| deterministic fires off axis | — | 0.60 | 0.63 | |
| first empty p50, deaths censored (s) | 3.0 | 4.9 | 4.5 | +3.6 |
| refill shells per tank | 7.5 | 11.1 | 11.1 | +2.5 |
| hit/shell | 0.22 | 0.30 | 0.30 | +2.6 |
| shells per second alive | 1.47 | 2.63 | 2.33 | +5.4 |

Verdict by the rule: the dump is settled. 10th shell at 2.3 s (< 3 s), off-axis p_fire 0.69
(> 0.5). The aligned trigger plateaus at 0.90 from s4 to s5. Aligned-close count 142, under the
300 floor for the ratio.
