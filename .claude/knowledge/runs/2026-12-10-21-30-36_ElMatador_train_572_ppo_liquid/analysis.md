# train_572_ppo_liquid — CSV analysis at 274 k (save_10)

| | |
|---|---|
| run | `outputs/train_572_ppo_liquid`, agent `ppo_liquid`, ElMatador |
| launch → last row | 2026-12-10 21:30 → 2026-12-11 07:24, **running** |
| final index | 274 k (save_10 written 07:17 at 270 k), 27.7 k steps/h, 887 k tank-steps/h |
| effective commit | `d05df503` (certain: clean tree at launch, binary built 21:30:35, no later commit) |

Train rules only (M7): nothing here supports a game verdict.

## What this run tests

Tactical training validated 2026-12-10 (G4, « Oui, gamma 0,9995 »; rule in
`../2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/matches/save_48_reserve_origin.md`).
Single variable against 571: $\gamma$ 0.998 → 0.9995 (effective horizon $0.1/(1-\gamma)$: 50 s →
200 s). `git diff b38d906d d05df503 -- arenai_*` = the three `*_hyperparams.h` gamma defaults
only. 571's `config.json` is missing, so the script's config diff is void; identity of the rest
rests on the code diff. Hypothesis: a 200 s horizon makes a held reserve pay, so the policy learns
to keep it. Decision rule: game matches at save_32 / save_48 (dry within 10 s against 571). Early
read at save_10: sampled probe at side 300 of 572 s10 and 571 s10 (emptied share, first empty
reserve, hit / shell).

## CSV reading

Breaks (overview plot + `cross_windows.py --at 125000`):

- 125 k: bin 1 (334–445) opens (571 261 k, 570 164 k; 571's recorded seed spread 84 k) at train
  hit 0.225 — lower than 571's 0.33 at its opening. Co-moving: side 290 → 340–360, hit 0.225 →
  0.201, kill/ep 8.2 → 6.7, miss 22.5 → 26.5 m by 170 k. `dry`, `fire`, `ep` flat across it.
- 110–125 k: Hc dip to −0.15 with kl 0.022 / clip 0.24 (peak of the run), back to ≈ 0 by 160 k.
- 187 k: one row with ev −126 (single rollout), neighbours 0.81–0.83; no other column moves.
- 180 k on: skip leaves 0, 0.012–0.015 at 240–274 k (571 0.018–0.037 at equal index).
- 235 k: bin 2 (445–594) opens (571 583 k, 570 352 k). ep 24 → 30 s, s 5.5 → 7.4 s at 270–274 k
  (side 486 in the last window).
- α: all six floored at 1e-4 from ≈ 150 k. Hd 0.69 → 0.54, slow, no step.

Per 30 k window, all sides mixed (572 / 571 / 570):

| to | side | hit | kill/ep | dry | fire |
|---|---|---|---|---|---|
| 60 k | 284 / 292 / 287 | 0.115 / 0.104 / 0.240 | 2.9 / 2.2 / 7.3 | 0.83 / 0.83 / 0.77 | 0.65 / 0.64 / 0.87 |
| 120 k | 285 / 294 / 289 | 0.215 / 0.211 / 0.328 | 7.7 / 6.7 / 13.7 | 0.79 / 0.79 / 0.71 | 0.85 / 0.80 / 1.06 |
| 180 k | 359 / 293 / 308 | 0.222 / 0.265 / 0.340 | 7.9 / 10.2 / 14.9 | 0.77 / 0.75 / 0.71 | 0.89 / 0.92 / 1.01 |
| 240 k | 374 / 289 / 343 | 0.260 / 0.324 / 0.340 | 10.5 / 14.9 / 14.0 | 0.75 / 0.67 / 0.71 | 0.90 / 1.13 / 0.89 |
| 270 k | 376 / 311 / 370 | 0.286 / 0.334 / 0.330 | 11.9 / 16.6 / 13.0 | 0.71 / 0.73 / 0.71 | 0.91 / 0.89 / 0.91 |

`dry` at equal spawn bin (row mean ± row sd; `dry` window 256 decisions ≈ one episode, `side` =
the row's episode):

| index | bin | 572 | 571 | 570 |
|---|---|---|---|---|
| 0–60 k | 0 | 0.844 ± 0.043 | 0.834 ± 0.049 | 0.793 ± 0.050 |
| 60–120 k | 0 | 0.799 ± 0.046 | 0.795 ± 0.056 | 0.715 ± 0.066 |
| 120–180 k | 0 | 0.771 ± 0.046 | 0.756 ± 0.056 | 0.708 ± 0.076 |
| 180–240 k | 0 | 0.717 ± 0.064 | 0.695 ± 0.074 | 0.702 ± 0.099 |
| 240–300 k | 0 | 0.676 ± 0.083 | 0.715 ± 0.137 | 0.682 ± 0.138 |
| 240–300 k | 1 | 0.714 ± 0.069 | 0.686 ± 0.097 | 0.715 ± 0.088 |
| 240–300 k | 2 | 0.735 ± 0.074 | — | — |

## Diagnosis

- Established: over 0–274 k the share of living-tank decisions taken with an empty reserve is
  0.84 → 0.68 in bin 0, superposed on 571 at every 60 k window (largest gap 0.04, row sd
  0.04–0.14). The longer horizon has moved nothing the CSV can see on the reserve at save_10.
- Established: 572 follows 571's bin-0 learning curve to 120 k (hit 0.215 vs 0.211), then its
  curriculum opens bins earlier (125 k / 235 k vs 261 k / 583 k); the lower all-sides hit and
  kill/ep after 120 k are side-confounded (359–376 vs 289–311).
- Within noise: early bin openings vs 571 (one seed each; 136 k gap against an 84 k spread).
- Undecided, not readable here: *when* the reserve empties. `dry` is a time share: 0.7–0.8 is
  compatible with ten shells gone in the first seconds as with a later emptying of a short life
  (`s` 4.4–7.4 s of mean lifetime of the dead). `fire` is blind to the opening salvo.
- Early-stop criteria of the G4 rule (save_19: bin 1 closed or train hit < 0.2): both already
  cleared at save_10 (bin 2 open, hit 0.29–0.33).

## Options and markers

- Early read planned by the G4 rule, now available (save_10 of both runs on disk): sampled probe,
  side 300, 32 tanks, 8 episodes, 572 s10 vs 571 s10 — emptied share, first empty reserve, hit /
  shell. Prediction if the horizon acts: later first-empty and lower emptied share at equal
  hit / shell; if not: equal within the episode spread. ≈ 8 min each, GPU shared with the
  training. Launch ⟹ G7.
- Markers: bin 3 opening (571 885 k, 570 617 k); skip beyond 0.05 (KL regime, 571 from 345 k);
  critic `ev` under the longer horizon (0.80–0.85 so far, no drift); game matches at save_32 /
  save_48 (the decision rule).
