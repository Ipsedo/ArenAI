# Run 575 — CSV analysis at 837 k

## Header

| | |
|---|---|
| run | `outputs/train_575_ppo_liquid`, ppo_liquid, 32 tanks |
| launch → last row | 2026-12-14 18:45 → 2026-12-15 15:59, running |
| final index | 837 k (save_31 at 837 k, `save_every` 27 k) |
| throughput | 39.4 k steps/h, 1.26 M tank-steps/h |
| effective commit | `abdbde2a` (clean tree at launch, binary built from it; high confidence) |

## What this run tests

Plan `2026-12-14_virtual-shell-reward.md` (`7ce5c712`). Against 574 (`c0b7920c` + `aim_shaping_scale` 3):

$$r_t = w R(m_t) + \sum_{k \in L_t} (R(d_k) + h_k) + K_t - E_t - M_t, \quad w = 0.01$$

- virtual shell bell $w R(m_t)$ added at every decision ($m_t$ = miss of a shell fired now at the best enemy in sight);
- aim potential shaping removed (`aim_shaping_scale` gone from config, CSV `aim_p` gone);
- hit damage pay $h_k$ restored.

**Confounded (G5, imposed by the developer 2026-12-14, « j'impose un seul entraînement »)**: three changes in one
run; no result is attributable to one of them. Decision rule (E4): game match at the save nearest 297 k vs 574
save_11.

## CSV reading

Bin 1 opens at 297 k (574: 78 k, 573: 163 k, 571: 261 k); no further bin by 837 k (571: bin 2 at 583 k, 573: 436 k, 574: none by 840 k). Means ± sd of rows per window,
equal index:

| run | window | frontier bin | side | hit ↑ | kill/ep ↑ | fire | dry ↓ | miss (m) ↓ | ep (s) | Hc | kl | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 571 | 285–300 k | 1 | 308 | 0.345 ± 0.012 | 17.0 ± 1.0 | 0.89 | 0.71 | 23.4 | 34 | −0.26 | 0.027 | 0.04 |
| 573 | 285–300 k | 1 | 339 | **0.379** ± 0.006 | **18.3** ± 0.3 | 0.85 | **0.55** | 24.3 | 55 | −0.11 | 0.017 | 0.00 |
| 574 | 285–300 k | 1 | 324 | 0.336 ± 0.015 | 17.4 ± 1.3 | 0.67 | 0.71 | 26.5 | 39 | −0.61 | 0.037 | 0.31 |
| 575 | 285–300 k | 0 | 294 | 0.355 ± 0.007 | 18.1 ± 0.5 | 0.82 | 0.69 | **22.1** | 43 | −0.44 | 0.035 | 0.13 |
| 571 | 390–408 k | 1 | 299 | 0.381 ± 0.005 | **20.7** ± 0.5 | 0.93 | 0.65 | **22.8** | 37 | −0.69 | 0.037 | 0.19 |
| 573 | 390–408 k | 1 | 358 | **0.389** ± 0.002 | 18.4 ± 0.3 | 0.41 | **0.64** | 23.1 | 82 | −0.22 | 0.022 | 0.02 |
| 574 | 390–408 k | 1 | 324 | 0.369 ± 0.006 | 19.8 ± 0.6 | 0.28 | 0.74 | 28.1 | 116 | −0.52 | 0.025 | 0.10 |
| 575 | 390–408 k | 1 | 314 | 0.362 ± 0.005 | 18.8 ± 0.4 | 0.60 | 0.71 | 22.9 | 56 | −0.72 | 0.040 | 0.23 |
| 571 | 540–586 k | 2 | 370 | 0.374 ± 0.019 | 19.7 ± 1.3 | 0.50 | 0.70 | 24.2 | 62 | −0.72 | 0.031 | 0.17 |
| 573 | 540–586 k | 2 | 400 | 0.382 ± 0.013 | 18.3 ± 0.9 | 0.27 | 0.69 | **20.9** | 132 | −0.53 | 0.024 | 0.03 |
| 574 | 540–586 k | 1 | 304 | **0.457** ± 0.026 | **22.6** ± 0.9 | 0.21 | **0.47** | 26.3 | 176 | −0.92 | 0.031 | 0.14 |
| 575 | 540–586 k | 1 | 324 | 0.381 ± 0.013 | 19.9 ± 0.9 | 0.33 | 0.70 | 22.2 | 109 | −0.57 | 0.033 | 0.24 |
| 571 | 765–810 k | 2 | 387 | 0.369 ± 0.029 | 19.1 ± 1.9 | 0.55 | 0.70 | 29.8 | 66 | −0.84 | 0.034 | 0.06 |
| 573 | 765–810 k | 2 | 438 | 0.342 ± 0.016 | 14.2 ± 1.1 | 0.29 | 0.64 | **20.0** | 148 | −0.65 | 0.025 | 0.02 |
| 574 | 765–810 k | 1 | 299 | **0.533** ± 0.012 | **23.0** ± 0.7 | 0.31 | **0.21** | 23.7 | 180 | −1.20 | 0.028 | 0.10 |
| 575 | 765–810 k | 1 | 346 | 0.452 ± 0.013 | 22.6 ± 0.5 | 0.34 | 0.49 | 24.9 | 168 | −0.78 | 0.030 | 0.09 |

- Trajectory: `hit` 0.094 → 0.355 and `kill/ep` 1.7 → 18.1 from 0–41 k to 285–300 k, monotone. The deficit to 574
  of the first 76 k (hit −0.067 at 60–76 k) is closed by 225–240 k (0.342 vs 0.312).
- `miss` of landed shells: minimum 18.1 m at 150–165 k, the lowest of the lineage at that index (573 19.6, 571
  21.8, 574 27.0); then 21.6 m at 225–240 k and 22.1 m at 285–300 k, before any bin opens. Co-moving from
  ≈ 165 k: `Hc` −0.08 → −0.34, `kl` 0.017 → 0.030, `ep` 32 → 43 s, `kill/ep` 10 → 17.
- Break at 297 k, bin 1 opening (side 294 → 340–370): `hit` 0.355 → 0.328, `kill/ep` 18.1 → 16.2, `r_hit`
  10.9e-3 → 8.0e-3 by 360–390 k, `miss` → 24.7 m, `fire` 0.82 → 0.39, `dry` 0.69 → 0.78; recovered at 390–408 k
  (`hit` 0.362, `kill/ep` 18.8, `miss` 22.9 m, `dry` 0.71) as the teacher returns to bin 0 (p_bin_0 0.64).
- Optimisation: `skip` leaves 0 at ≈ 200 k and reaches 0.23 at 390–408 k with `kl` 0.040 (target 0.05), `clip`
  0.24–0.26, `Hc` −0.72 and still falling; all α at their floor from 165 k (canon α just off it at 390–405 k).
  Single-row `ev` dips at 28 k and 250 k, recovered on the next row.
- 408 → 586 k (saves 16–21), 15 k windows: `hit` 0.36–0.39 and `kill/ep` 19.1–20.5 flat, `miss` 21.5–23.3 m,
  `dry` 0.65–0.81 without trend. `ep` 60 → 116 s between 405–420 k and 555–570 k (step at 465–525 k), at
  equal `kill/ep`; `r` per decision 12.4e-3 (435–450 k) → 7.6e-3 (540–586 k) is that dilution: `r` × `ep` goes
  0.77 → 0.83. `s` 7.5–8.8 → 9.9–11.3 s at 525–570 k, back to 7.4 s at 570–585 k. `skip` peaks at 0.32
  (435–465 k) and settles at 0.21–0.25; `Hc` −0.81 (435–450 k) → −0.48 (555–570 k) → −0.70; `ev` 0.37 ± 0.61 at
  540–555 k (row dips), 0.80 after.
- 586 → 837 k (saves 22–31), 15 k windows. To 690 k: `hit` 0.35–0.38, `kill/ep` 17.0–19.3, `dry` 0.64–0.83, the
  teacher on bin 1 (p_bin_1 0.69–0.89), `miss` 22.6 → 25.5 m. Turn at ≈ 690 k, monotone on `hit`: 0.376
  (675–690 k) → 0.392 → 0.407 → 0.414 → 0.419 → 0.429 → 0.454 → 0.463 (780–795 k), `kill/ep` 19.0 → 23.1, `dry`
  0.71 → 0.38–0.49 (equal in both spawn bins: 0.46 ± 0.26 on bin 0 and 0.52 ± 0.24 on bin 1 at 765–810 k), `ep`
  114 → 175 s (cap 180 s), `s` 10.2 → 13–15 s. `miss` peaks at 26.8 m (720–750 k) and returns to 24.6 m. At
  810–837 k: `hit` 0.440 ± 0.011, `kill/ep` 22.3 ± 0.5, `dry` 0.45, `ep` 157 s.
- Optimisation over the turn: `skip` 0.22 → 0.07–0.09 (750–795 k) with `kl` 0.035 → 0.025, then back to 0.20 with
  `kl` 0.035 at 810–837 k; `Hc` −0.45 (705–720 k) → −0.81 (810–837 k), minimum −1.10 at 803 k; `Hd` 0.42 → 0.37;
  all α at their floor.
- Against 574: at 765–810 k 575 equals 574 at 540–586 k (`hit` 0.452 vs 0.457, `kill/ep` 22.6 vs 22.6, `dry` 0.49
  vs 0.47, `ep` 168 vs 176 s), a lag of ≈ 225 k; 574's own turn sits at 540–570 k (`hit` 0.410 → 0.445, `dry`
  0.65 → 0.52). At equal index 574 stays ahead on `hit` (0.533) and on `dry` at equal spawn bin 0 (0.21 ± 0.17,
  n 49, vs 0.46 ± 0.26, n 28), level on `kill/ep`.
- Reward terms per tank-decision, ×1e-3 (hit pay = −`r_rcv`; kill + death ≤ 0, so the last column bounds the
  virtual shell from below):

  | window | landed shell bell (`r_hit`) | hit pay | kill + death + virtual shell (`r − r_hit`) | `r` |
  |---|---|---|---|---|
  | 0–10 k | −1.50 | +0.59 | −0.44 | −1.95 |
  | 60–76 k | +2.29 | +1.62 | +0.37 | +2.67 |
  | 150–165 k | +6.73 | +2.97 | +1.19 | +7.92 |
  | 225–240 k | +10.33 | +4.55 | +1.20 | +11.53 |
  | 285–300 k | +10.86 | +5.05 | +1.06 | +11.92 |
  | 390–408 k | +8.50 | +3.35 | +1.27 | +9.77 |
  | 435–450 k | +11.32 | +4.39 | +1.11 | +12.44 |
  | 540–586 k | +6.74 | +2.54 | +0.85 | +7.59 |
  | 630–675 k | +5.12 | +2.04 | +1.54 | +6.66 |
  | 720–765 k | +4.87 | +1.96 | +0.49 | +5.36 |
  | 765–810 k | +6.10 | +2.31 | +0.41 | +6.52 |
  | 810–837 k | +6.59 | +2.55 | +0.59 | +7.18 |

## Diagnosis

- Established: learns without a regime break to 297 k; at equal index its train outcome joins 571 and 574 within
  their row sd at 285–300 k and at 390–408 k, under 573 on `hit`.
- Established: landed miss under 574's at every window (22–25 m vs 26–31 m), equal to 571 / 573 from 285 k.
- Established: the frontier opens later than in the three reference runs (297 k vs 78–261 k).
- Established: train outcome flat from 405 k to 690 k (`hit` 0.35–0.39, `dry` 0.64–0.83), with 571 and 573 and
  under 574 at equal index and equal frontier bin. One seed each.
- Established: turn at ≈ 690 k, over 10 consecutive 15 k windows — `hit` 0.376 → 0.44–0.46, `kill/ep` 19.0 →
  22.3–23.1, `dry` 0.71 → 0.45–0.49 in both spawn bins, `ep` 114 → 157–175 s; 571 and 573 show none by 840 k
  (`hit` 0.34–0.37, `dry` 0.64–0.70 at 765–810 k).
- Established: the turn reproduces 574's with a lag of ≈ 225 k (575 at 765–810 k ≡ 574 at 540–586 k on `hit`,
  `kill/ep`, `dry`, `ep`); at equal index 574 remains ahead on `hit` (0.533 vs 0.452) and `dry` (0.21 vs 0.49).
- Indicative: episodes at the 180 s cap; `r − r_hit` 1.54e-3 (630–675 k) → 0.41e-3 (765–810 k) while `r` × `ep`
  goes 0.83 (540–586 k) → 1.09 (765–810 k); the split between the virtual shell and kill + death is not in the
  CSV.
- Indicative: `skip` back to 0.20 and `Hc` −0.81 at 810–837 k after the 0.07–0.09 trough of the turn.
- Established: entering the KL regime from ≈ 300 k (`skip` 0.13 → 0.23), as 574 did from ≈ 150 k.
- Indicative: the bound on the virtual shell term stops rising at ≈ 150 k (+1.19e-3, then +1.06e-3 … +1.27e-3 to
  408 k) while the landed shell bell goes on to 285–300 k (kill + death not separable).
- Undecided from the CSV: reserve dump, trigger selectivity, aim by distance, low gun, and the game outcome —
  the last game reading is save_20 (540 k), before the turn (`matches/save_20.md`).

## Markers

- Game match of a save after the turn (save_29 783 k, save_30 810 k, save_31 837 k) against 574 at equal index.
- Bin 2 opening; `dry` under 0.3 (574: 0.29 at 720–765 k); `Hc` held under −1 (574 from ≈ 700 k); `skip` back
  above 0.25.
