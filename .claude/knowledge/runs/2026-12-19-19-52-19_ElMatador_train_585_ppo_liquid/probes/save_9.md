# train_585 save_1 → save_9 — side 290, 4 episodes, stochastic, train rules (death at empty reserve)

Binary `build/arenai_agent/arenai_agent_probe` built 2026-12-19 19:10 from the tree of `14467c65`
(sources older than the build, `make -n` empty, `is_disarmed`/`retire` exported): run's code,
`--force` for the mtime-dated diff. GPU shared with the training of 585. Probed 2026-12-20 02:09–02:16.

| save | index | shells by 3 s | 1st empty (s) | emptied by 3 s | armed p_fire aligned | off axis | gap | n aligned | hit/shell | median life (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 27 k | 9.85 | 2.93 | 0.48 | 0.58 | 0.57 | 0.01 | 44 | 0.078 | 9.5 |
| 2 | 54 k | — | 2.4 | — | 0.72 | 0.71 | 0.01 | 16 | 0.094 | 4.7 |
| 3 | 81 k | 10.45 | 2.25 | 0.70 | 0.78 | 0.79 | −0.01 | 26 | 0.076 | 3.7 |
| 4 | 108 k | 10.78 | 2.25 | 0.76 | 0.83 | 0.83 | 0.00 | 45 | 0.105 | 3.7 |
| 5 | 135 k | 10.84 | 2.28 | 0.73 | 0.84 | 0.85 | −0.02 | 20 | 0.101 | 3.9 |
| 6 | 162 k | 11.03 | 2.14 | 0.70 | 0.89 | 0.87 | 0.02 | 39 | 0.115 | 4.1 |
| 7 | 189 k | 10.63 | 2.18 | 0.73 | 0.87 | 0.83 | 0.05 | 5 | 0.099 | 4.8 |
| 8 | 216 k | 10.68 | 2.26 | 0.70 | 0.88 | 0.75 | 0.13 | 21 | 0.096 | 5.5 |
| 9 | 243 k | 10.49 | 2.49 | 0.62 | 0.90 | 0.68 | 0.22 | 38 | 0.101 | 4.4 |

Episode means from `reserve_reading.py` (first empty: per-episode median; save_2 from the probe summary).

**Decision rule** (`docs/decisions.md` 2026-12-19): restraint iff at two consecutive saves the 10th
shell is fired after 3 s and aligned − off-axis ≥ 0.2; trigger lost iff aligned p_fire < 0.5 at
save_2 or later.

- Restraint: **not learned.** The 10th shell leaves before 3 s at every save from save_3 (shells
  by 3 s ≥ 10.4); first empty reserve 2.1–2.5 s, flat. The gap reaches 0.22 at save_9 only, one
  save, n aligned 38 (< 300: noise floor).
- Trigger: **kept** (aligned p_fire ≥ 0.72 from save_2).
- vs 584 save_5 (135 k, side 290): shells by 3 s 10.5 vs 10.75 (−0.4 se), aligned / off-axis p_fire
  0.90 / 0.68 vs 0.90 / 0.69: same dump, same trigger. hit/shell 0.101 vs 0.295 (−12 se), aligned
  shots 0.27 vs 0.50 (−6.8 se): 585 shoots less on target.
- Death sets the life: median life 3.7–5.5 s ≈ first empty + flight time; 584's 9.95 s was the
  all-dry episode end.

Undecided, to watch: off-axis p_fire falls 0.87 → 0.75 → 0.68 over save_6 → save_9 while aligned
holds 0.88–0.90 (per-episode sd 0.01–0.06): a selectivity onset or noise; save_10 decides the
second consecutive save of the gap rule, the reserve half stays unmet.
