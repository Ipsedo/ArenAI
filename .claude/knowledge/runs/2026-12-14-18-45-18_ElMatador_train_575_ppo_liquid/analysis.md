# Run 575 — CSV analysis at 76 k

## Header

| | |
|---|---|
| run | `outputs/train_575_ppo_liquid`, ppo_liquid, 32 tanks |
| launch → last row | 2026-12-14 18:45 → 21:47, running |
| final index | 75.5 k (save_2 at 54 k, `save_every` 27 k) |
| throughput | 24.8 k steps/h, 0.79 M tank-steps/h |
| effective commit | `abdbde2a` (clean tree at launch, binary built from it; high confidence) |

## What this run tests

Plan `2026-12-14_virtual-shell-reward.md` (`7ce5c712`). Against 574 (`c0b7920c` + `aim_shaping_scale` 3):

$$r_t = w R(m_t) + \sum_{k \in L_t} (R(d_k) + h_k) + K_t - E_t - M_t, \quad w = 0.01$$

- virtual shell bell $w R(m_t)$ added at every decision ($m_t$ = miss of a shell fired now at the best enemy in sight);
- aim potential shaping removed (`aim_shaping_scale` gone from config, CSV `aim_p` gone);
- hit damage pay $h_k$ restored.

**Confounded (G5, imposed by the developer 2026-12-14, « j'impose un seul entraînement »)**: three changes in one
run; no result is attributable to one of them. Decision rule (E4): game match at the save nearest 297 k vs 574
save_11; early stop at 100–150 k if `fire` < 0.05 with `hit` not rising.

## CSV reading (bin 0 only, side ≈ 290; no bin opened)

Means ± sd of rows per window, equal index, every run at frontier bin 0:

| run | window | hit ↑ | kill/ep ↑ | fire | dry ↓ | miss (m) ↓ | Hc | kl | skip |
|---|---|---|---|---|---|---|---|---|---|
| 571 | 60–76 k | 0.152 ± 0.024 | 4.1 ± 1.0 | 0.74 | 0.80 | 22.9 | 0.129 | 0.010 | 0 |
| 573 | 60–76 k | 0.214 ± 0.016 | 5.7 ± 1.2 | 0.84 | 0.79 | 20.5 | −0.011 | 0.014 | 0 |
| 574 | 60–76 k | **0.238** ± 0.007 | **10.3** ± 0.6 | 0.95 | **0.74** | 24.1 | −0.260 | 0.029 | 0.019 |
| 575 | 60–76 k | 0.171 ± 0.013 | 4.7 ± 0.6 | 0.64 | 0.80 | **20.1** | 0.025 | 0.011 | 0 |

575 against 574 over the three windows 20–40 / 40–60 / 60–76 k:

| | 20–40 k | 40–60 k | 60–76 k |
|---|---|---|---|
| hit 575 / 574 | 0.109 / 0.208 | 0.145 / 0.228 | 0.171 / 0.238 |
| hit gap | −0.099 | −0.083 | −0.067 |
| kill/ep 575 / 574 | 2.2 / 7.6 | 3.8 / 9.6 | 4.7 / 10.3 |
| landed miss (m) 575 / 574 | 22.3 / 22.2 | 21.0 / 25.0 | 20.1 / 24.1 |

- Trajectory: monotone, no regime break. `hit` 0.069 → 0.191 (last row), `kill/ep` 0.8 → 5.9, `miss` 24.6 →
  19.5 m, `s` 4.3 → 5.7 s. Dip of `hit` / `kill` at 52–58 k (0.18 → 0.13, 5.4 → 3.0) recovered by 62 k:
  16-episode window, within its sd.
- 575 still climbs where 574 flattens: the hit gap closes by ≈ 0.016 per 20 k; `kill/ep` ratio 3.5 → 2.6 → 2.2.
- Landed miss is the lowest of the lineage at equal index (20.1 m; 573 20.5, 571 22.9, 574 24.1).
- Optimisation: `kl` 0.004 → 0.012 (target 0.05), `skip` 0, `clip` 0.05 → 0.16; `Hc` 0.11 → 0.025, first
  negative rows at 74–76 k (573 crossed zero in the same window, 574 at ≈ 30 k). All α at floor, decaying together.
  Single-row `ev` −3.15 at 28 k, recovered next row.
- `fire` 0.64 at 60–76 k, the lowest of the four (574 0.95); `dry` 0.80 = 571 / 573, within noise of 574 (0.74 ± 0.07).
- Reward terms per tank-decision, ×1e-3, windows 0–10 / 10–20 / 20–40 / 40–60 / 60–76 k (hit pay = −`r_rcv`:
  every damage paid to the shooter is charged to the victim, `DAMAGE_REWARD` 1 on both sides):

  | term | 0–10 k | 10–20 k | 20–40 k | 40–60 k | 60–76 k |
  |---|---|---|---|---|---|
  | landed shell bell (`r_hit`) | −1.50 | −1.09 | −0.40 | +1.07 | +2.29 |
  | hit pay (−`r_rcv`) | +0.59 | +0.60 | +0.77 | +1.23 | +1.62 |
  | received (`r_rcv`) | −0.59 | −0.60 | −0.77 | −1.23 | −1.62 |
  | kill + death + virtual shell (`r − r_hit`) | −0.44 | −0.40 | −0.23 | +0.14 | +0.37 |

  `KILL_REWARD` = `DEATH_PENALTY` = 1 ⟹ kill + death ≤ 0 ⟹ virtual shell term ≥ +0.37e-3 at 60–76 k (mean
  $R(m_t)$ ≥ 0.037, floor −0.1, peak 1), of `r` 2.67e-3. 574's kill + death (same code path, no virtual shell)
  stays at −0.27e-3 … −0.30e-3 from 0 to 76 k while kill/ep goes 1.2 → 10.3.
- Early-stop rule at 76 k: not met (`fire` 0.64, `hit` rising); its window 100–150 k opens ≈ 22:45.

## Diagnosis

- Established: learns without instability and without KL regime; on train outcome at equal index it sits
  between 571 and 573, below 574 (hit −0.067, kill/ep ÷ 2.2 at 60–76 k), with a gap to 574 that narrows over
  three windows.
- Established: tightest landed miss of the lineage at equal index.
- Within noise: `dry` vs lineage; the 52–58 k dip.
- Established: the virtual shell term is positive on the training side at 60–76 k (≥ +0.37e-3 per tank-decision);
  at save_2 on side 500 it nets to zero (−0.07e-3 ± 0.06e-3, `probes/save_2.md`).
- Indicative: its rise over the run (the last row above moves by +0.81e-3; kill + death not separable, flat in 574).
- Undecided from the CSV: panorama use, far aim, reserve selectivity at
  76 k (save_2 reading in `probes/save_2.md`); whether the lower `fire` is a held trigger or fewer armed states.

## Options (no decision)

- Trajectory of panorama read and aim under 150 m: same probe pair on save_3 (81 k) against 574 save_3
  (`probe-checkpoint`, launch gate).

## Markers

- Early stop window 100–150 k (≈ 22:45 → 00:45): `fire` < 0.05 with `hit` flat.
- Bin 1 opening (574 78 k, 573 163 k, 571 261 k).
- Decision save ≈ 297 k (save_11, ≈ 06:40 on 2026-12-15 at 24.8 k steps/h): game match vs 574 save_11 per E4.
