# train_569_ppo_liquid — CSV at 166 k

**Header.** PPO liquid, launched 2026-12-06 06:32, last row 11:47, running, index 166 k, 31.7 k steps/h
(1.01 M tank-steps/h). Effective commit: `d60512c7` (probable — binaries built 06:29 / 06:31, before the
07:05 commit; `run.md` "clean tree" was likely recorded after the commit).

**What it tests.** 568 + aim shaping credit routed to the aim heads only (`ppo_objective.cpp`, trainers),
config identical to 568 ⟹ single variable, one seed.

**CSV reading, equal index vs 568** (curriculum bin 0 for both until bin 1 opens):

| window | hit 568 / 569 | kill/ep | fire | dry | skip |
|---|---|---|---|---|---|
| 66–100 k | 0.331 / 0.319 | 15.9 / 15.3 | 1.17 / 1.25 | 0.695 / 0.708 | 0.092 / 0.071 |
| 100–133 k | 0.346 / 0.348 | 17.2 / 17.6 | 1.27 / 1.36 | 0.677 / 0.687 | 0.113 / 0.108 |
| 133–150 k | 0.332 / 0.353 | 16.5 / 18.1 | 1.29 / 1.55 | 0.683 / 0.645 | 0.120 / 0.138 |
| 150–167 k | 0.343 / 0.329 | 16.6 / 15.6 | 1.44 / 1.24 | 0.642 / 0.708 | 0.116 / 0.135 |

Bin 1 opens at 148 k vs 135 k (within ±30 k). Last window not comparable: 569 plays bin 1 more
(mean side 354 vs 313). `aim_p` 0.20 flat in both. Hc −0.40, skip 0.13–0.14 (KL regime, as 568).

**Diagnosis.** Established: no CSV difference beyond noise at equal index (hit, kill, fire, dry, episode
length 23 s, curriculum pace). Undecided: anything about the turret, trigger selectivity, reserve dump
(invisible in the CSV) and game outcome.

**Options / markers.** Game match 569 s6 vs 568 s6 (G7) — the only verdict; probe s6 turret<5° / σ canon
vs 568 s6; watch bin 2 opening (568: 225 k) and `alpha_canon_x` (568 rising from 67 k; 569 0.66e-3 at 166 k
vs 0.76e-3).

**Addendum — Hd (developer's remark).** Hd falls far earlier than 568 and 567 (Hd ≈ H(zoom), fire masked outside armed
states): first Hd < 0.60 at 56 k vs 193 k (568) / 132 k (567); < 0.55 at 90 k vs 345 k / 182 k; 83–100 k window
0.554 ± 0.019 vs 0.677 ± 0.003 (568). Beyond noise, code-attributable (single variable). Lead: in 568 the aim shaping
term entered the advantage of the zoom/fire heads, which cannot affect it ⟹ noise in their gradient; 569 removes it,
so zoom converges sooner. Unknown from the CSV: which zoom state wins, and whether the trigger (masked in Hd)
also sharpens — probe s6 vs 568 s6.
