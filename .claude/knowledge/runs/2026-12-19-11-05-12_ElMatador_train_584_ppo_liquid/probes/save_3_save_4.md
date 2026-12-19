# 584 save_3 (81k), save_4 (108k) — probe, side 290, 4 episodes, stochastic

2026-12-19 16:09, binary `856926bf` (no inference diff with run code `4254bcf3`), GPU shared with
run 584 training. Economy from `config.json`: 10 shells, +2 per hit, max 30. Readings:
`reserve_reading.py` (mean ± sd over episodes; se of difference vs s1).

| side 290 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| armed p_fire aligned (< 5°, < 40 m) | 0.71 | — | 0.84 | 0.90 |
| armed p_fire off axis (≥ 20°) | 0.62 | — | 0.59 | 0.63 |
| trigger ratio | 1.15 | 1.29 | 1.40 | 1.39 |
| deterministic fires off axis | — | — | — | 0.60 |
| shots fired ≥ 20° off axis | 0.14 | — | 0.14 | 0.18 |
| shells per tank by 3 s | 10.3 | — | 10.3 | 11.1 |
| shots/s per tank | 1.49 | 1.97 | 2.29 | 2.75 |
| hit/shell | 0.22 | 0.27 | 0.27 | 0.30 |
| tank-episodes emptied | 0.91 | 0.85 | 0.82 | 0.71 |
| first empty p50 (s) | 2.8 | 3.0 | 3.8 | 4.5 |
| median life (s) | 12.8 | — | 9.8 | 8.8 |

## Reading

- Trigger: aligned p_fire rises 0.71 → 0.90 (+24 se vs s1), off-axis stays at 0.6. The trigger
  learns to fire more when aligned; it does not learn to hold off axis. Aligned-close count at
  s4 is 247, under the 300 floor for the ratio; the aligned p_fire rise itself is consistent
  across episodes (sd 0.009).
- Dump: not receding by restraint. Shells fired by 3 s go up (10.3 → 11.1, +2.1 se), shots/s
  ×1.8. Emptied falls 0.91 → 0.71 and first empty moves 2.8 → 4.5 s, explained by refill
  (hit/shell 0.22 → 0.30 at +2 shells per hit) and shorter lives (12.8 → 8.8 s; a tank killed
  before emptying counts as not emptied), not by holding fire. Not isolated: refill and death
  are not separated from restraint by this probe.
- Deterministic mode would still fire off axis (0.60 > 0.5).

## Split: deaths vs refill vs pace (2026-12-19 16:40)

Same exports (s1–s4, side 290). Per tank-episode, Kaplan-Meier with censoring at death or episode
end removes early deaths; event "10th shell fired" (10 = starting reserve) also removes refill.
Mean ± sd over 4 episodes, (x) = (s4 − s1) / se.

| side 290 | s1 | s2 | s3 | s4 | (x) |
|---|---|---|---|---|---|
| raw: emptied by end | 0.91 | 0.85 | 0.82 | 0.71 | −4.3 |
| deaths removed: empty by 3 s | 0.55 | 0.44 | 0.32 | 0.27 | −5.3 |
| deaths removed: first empty p50 (s) | 3.0 | 3.3 | 4.1 | 4.9 | +4.7 |
| deaths + refill removed: 10th shell by 3 s | 0.84 | 0.81 | 0.75 | 0.78 | −1.0 |
| deaths + refill removed: 10th shell p50 (s) | 2.4 | 2.5 | 2.5 | 2.2 | −1.5 |
| refill shells per tank (2 × hits) | 7.5 | 9.8 | 9.8 | 11.1 | +2.2 |
| shells per second alive | 1.47 | 1.86 | 2.18 | 2.63 | +7.8 |

- Early deaths explain none of the later empty: with deaths censored the shift is as large
  (3.0 → 4.9 s) as raw (2.8 → 4.5 s).
- Refill explains it: the starting 10 shells are gone at 2.2–2.5 s at every save; only the reserve
  regained from hits arrives later. No restraint at the median; a small tail at 5 s (10th shell
  by 5 s 0.92 → 0.86, −2.6 se).
- Refill is not independent of the policy: it comes from hits, which rise with the aligned
  trigger. KM assumes death independent of emptying; not checked.
