# train_572_ppo_liquid — CSV analysis at 649 k (save_24)

| | |
|---|---|
| run | `outputs/train_572_ppo_liquid`, agent `ppo_liquid`, ElMatador |
| launch → last row | 2026-12-10 21:30 → 2026-12-11 16:42, **running** |
| final index | 649 k (save_24 written 16:40 at 648 k); 33.8 k steps/h on average, 39.5 k steps/h over saves 21–24 (41 min per save) |
| effective commit | `d05df503` (certain: clean tree at launch, binary built 21:30:35; later commits are knowledge notes and the game preset) |
| next decision points | save_32 ≈ 22:10 on 12-11, save_48 ≈ 09:05 on 12-12 (41 min per save) |

Train rules only (M7): nothing here supports a game verdict. Supersedes the reading at 274 k
(save_10, commit `ab1c286d`).

## What this run tests

Tactical training validated 2026-12-10 (G4, « Oui, gamma 0,9995 »; rule in
`../2026-12-08-21-03-00_ElMatador_train_571_ppo_liquid/matches/save_48_reserve_origin.md`).
Single variable against 571: $\gamma$ 0.998 → 0.9995 (effective horizon $0.1/(1-\gamma)$: 50 s →
200 s). `git diff b38d906d d05df503 -- arenai_*` = the three `*_hyperparams.h` gamma defaults
only. 571's `config.json` is missing, so the script's config diff is void; identity of the rest
rests on the code diff. Hypothesis: a 200 s horizon makes a held reserve pay, so the policy learns
to keep it. Decision rule: game matches at save_32 / save_48, sides 500 / 1000, tank-matches dry
within 10 s against 571 (0.36 / 0.38 at s32, 0.27 / 0.23 at s48). Early-stop criteria of save_19
cleared since save_10.

Side fact: the developer shipped save_15 as the game's only PPO liquid preset (`95fd1ad9`,
2026-12-11 11:37). No verbatim verdict in `game_labels.md`, no game match on any save of 572.

## CSV reading

Spawn bins (geometric): 250 / 334 / 445 / 595 / 794 / 1059 / 1414.

Curriculum openings (index of the first row with $p_{bin} > 0$; one seed each, recorded seed
spread 84 k at one milestone):

| bin opened | 572 | 571 | 570 |
|---|---|---|---|
| 1 (334–445) | **125 k** | 261 k | 164 k |
| 2 (445–595) | **235 k** | 583 k | 352 k |
| 3 (595–794) | **556 k** | 885 k | 617 k |
| 4 (794–1059) | closed at 649 k | closed at 1954 k | 1371 k |

Breaks (overview plot + `cross_windows.py --at 300000 / 400000 / 490000 / 560000`):

- 270–315 k: hit 0.305 → 0.362, kill/ep 13.0 → 17.9, ep 27.5 → 41.9 s. Hc leaves ≈ −0.10 and
  falls to −0.38 by 345 k, Hd 0.545 → 0.475, kl 0.021 → 0.032; skip follows (0.013 → 0.070 at
  330–345 k). Hc leads skip by ≈ 30 k.
- 315–445 k: KL regime. skip 0.04 → 0.18 (peak 0.184 at 437 k), kl 0.032–0.038 (target 0.05),
  Hc −0.35 → −0.64. hit 0.36 → 0.384 and kill/ep 17.3 → 19.7 keep rising through it.
- 400 k: `r` peaks (0.0124) then falls to 0.0053 at 649 k; `r_hit` and `r_rcv` shrink by the same
  factor, `v` loss 0.022 → 0.008. Co-moving: ep 38 → 70 s, fire 0.95 → 0.47. `r` is a mean per
  tank-decision: kill/ep ÷ ep goes 0.49 → 0.23 per s (×0.47) while `r` goes ×0.43 — the fall is
  the episode lengthening plus the harder sides after 556 k, not a fall of the per-episode
  outcome (kill/ep 18.7 → 19–21 until 555 k).
- 445–555 k: episodes lengthen, ep 51 → 97 s at 490–505 k (max 103.6 at 496 k) then 60–75 s;
  fire 0.73 → 0.32–0.53; skip decays 0.18 → 0.056; hit / kill/ep flat at 0.37 / 19; `dry` does
  not fall with fire (0.56–0.70).
- ≈ 460 k on: `alpha_canon_x` leaves its floor, 1.0e-4 → 1.9e-4 at 649 k, still rising
  (turret-yaw entropy under its target); the five other α stay floored. 571: canon_y off floor at
  840 k, canon_x at 1245 k; 570: canon_y at 680 k.
- 556 k: bin 3 opens. side 364–413 → 493–519, hit 0.362 → 0.312, kill/ep 18.9 → 15.1, miss
  30.3 → 36.6 m by 605 k; skip back up 0.056 → 0.098; all four open bins at $p = 0.25$ from 560
  to ≈ 620 k (uniform after the opening), then the teacher weights bins 2–3 (last row 0.38 /
  0.39).
- 591 k: Hd minimum 0.329, then 0.36 → 0.42 at 649 k (Hd ≈ H(zoom) with the fire head masked
  outside armed states). 571 showed the same rise at 1170–1200 k (0.26 → 0.41).
- ev: 0.65–0.85 per 15 k window, isolated one-rollout outliers (−126 at 187 k, a 0.47 ± 0.77
  window at 530–545 k); no drift under the longer horizon (571 0.71–0.81 at equal index).

All sides mixed, by frontier state (whole period where the highest open bin is F; row means):

| frontier | run | index | side | hit | kill/ep | ep (s) | dry | fire | miss (m) |
|---|---|---|---|---|---|---|---|---|---|
| bin 2 | 572 | 235–555 k | 409 | 0.353 | 17.3 | 49.5 | 0.657 | 0.75 | 28.1 |
| bin 2 | 571 | 583–884 k | 408 | 0.353 | 17.9 | 77.9 | 0.717 | 0.47 | 27.7 |
| bin 2 | 570 | 352–616 k | 394 | 0.361 | 16.0 | 64.9 | 0.671 | 0.60 | 21.2 |
| bin 3, start | 572 | 556–649 k | 511 | 0.326 | 15.7 | 69.9 | 0.715 | 0.47 | 34.3 |
| bin 3, first third | 571 | 885–1241 k | 472 | 0.333 | 16.4 | 89.7 | 0.771 | 0.34 | 31.4 |
| bin 3, first third | 570 | 617–867 k | 467 | 0.332 | 13.6 | 80.9 | 0.721 | 0.45 | 22.0 |

Last third of 572's bin-2 period (449–555 k): ep 71.7 s, fire 0.48, dry 0.681 — the same regime
as 571's bin-2 period (78 s, 0.47, 0.717).

`dry` at equal spawn bin (row mean ± row sd, n rows; `side` = the row's episode):

| index | bin | 572 | 571 | 570 |
|---|---|---|---|---|
| 0–120 k | 0 | 0.821 ± 0.050 (133) | 0.814 ± 0.056 (133) | 0.754 ± 0.070 (133) |
| 120–240 k | 0 | 0.748 ± 0.060 (56) | 0.726 ± 0.072 (133) | 0.706 ± 0.083 (89) |
| 240–360 k | 0 | 0.633 ± 0.136 (44) | 0.686 ± 0.125 (89) | 0.646 ± 0.131 (41) |
| 240–360 k | 1 | 0.645 ± 0.114 (37) | 0.684 ± 0.113 (45) | 0.707 ± 0.111 (90) |
| 360–480 k | 0 | 0.559 ± 0.174 (18) | 0.651 ± 0.120 (72) | 0.613 ± 0.182 (46) |
| 360–480 k | 1 | 0.627 ± 0.158 (74) | 0.671 ± 0.120 (61) | 0.674 ± 0.177 (33) |
| 480–600 k | 0 | 0.679 ± 0.197 (50) | 0.642 ± 0.159 (59) | 0.639 ± 0.207 (79) |
| 480–600 k | 1 | 0.678 ± 0.225 (27) | 0.710 ± 0.146 (69) | 0.622 ± 0.209 (16) |
| 480–600 k | 2 | 0.736 ± 0.168 (37) | — (6 rows) | 0.734 ± 0.202 (39) |
| 600–649 k | 2 | 0.706 ± 0.138 (19) | 0.779 ± 0.164 (43, to 720 k) | 0.760 ± 0.171 (39, to 720 k) |
| 600–649 k | 3 | 0.734 ± 0.192 (16) | — | 0.775 ± 0.157 (27, to 720 k) |

## Diagnosis

- Established: 572 opens bins 1 / 2 / 3 at 125 / 235 / 556 k, the earliest of the three runs at
  every milestone (571 261 / 583 / 885 k; 570 164 / 352 / 617 k). Against 571 the gaps (136 /
  348 / 329 k) exceed the recorded 84 k seed spread; against 570 they do not at bin 3 (61 k).
  One seed per run: the curriculum is not behind, a lead is not established.
- Established: at equal frontier state the train outcome equals 571's — bin 2: hit 0.353 vs
  0.353, kill/ep 17.3 vs 17.9, miss 28.1 vs 27.7 m; bin 3 start: 0.326 / 15.7 vs 0.333 / 16.4 on
  a larger mean side (511 vs 472). The longer horizon neither raised nor lowered what the CSV
  sees of combat.
- Established: the `r` fall from 400 k is a per-decision dilution (episodes ×1.9 longer) plus
  the bin-3 sides; the per-episode outcome did not regress before 556 k.
- Within noise: `dry` at equal bin. Signs alternate across windows (bin 0: −0.05, −0.09, +0.04
  against 571 at 240–360 / 360–480 / 480–600 k), row sd 0.11–0.23; the largest gap is 2.1 se on
  18 rows. Still no effect of the horizon on the reserve readable in the CSV.
- Lineage pattern, not specific to $\gamma$: the lengthening of episodes with fire halved once
  bin 2 is open (572 72 s / 0.48, 571 78 s / 0.47, 570 65–84 s / 0.48–0.60), with `dry` unchanged.
- Leads, no cause attached: `alpha_canon_x` off its floor from ≈ 460 k (earlier than 571 / 570,
  where canon_y left first); miss 34–37 m at bin 3 against 571's 31 m (side 511 vs 472,
  side-confounded); Hd rising since 591 k.
- Undecided, not readable here: *when* the reserve empties, the only metric of the decision
  rule. `dry` is a time share and `fire` is blind to the opening salvo. Last reading of it:
  probe save_10 (emptying ≈ 1 s later than 571, opening salvo unchanged).

## Options and markers

- Decision rule (G4), unchanged: game matches of 572 save_32 against 571 save_32 (on disk:
  dry within 10 s 0.36 ± 0.09 / 0.38 ± 0.09), then save_48. save_32 expected ≈ 22:10 on 12-11.
  ≈ 18 min per checkpoint with the training on the GPU. Launch ⟹ G7.
- Early read available now, indicator only: sampled probe of 572 save_24 and 571 save_24 (both
  on disk), side 300 as at save_10, optionally side 500 (bins 2–3, where 572 now trains).
  Prediction if the horizon acts: the save_10 gap grows (first empty reserve later by more than
  the episode spread, emptied by 10 s lower beyond 3 se) at equal hit / shell; if not: gap ≤ the
  save_10 one (≈ 1 s). ≈ 2 min per probe at side 300, ≈ 8 min at side 500, GPU shared. Launch ⟹
  G7. Does not replace the rule.
- Markers: bin 4 opening (570 1371 k, 571 never); skip beyond 0.18 (571 0.25 at 480 k);
  `alpha_canon_x` slope and `alpha_canon_y` leaving the floor (570 680 k, with miss +7 m); miss
  at bin 3 against 571's 31 m once the mean sides match; ev under 0.5 over a full 15 k window.
