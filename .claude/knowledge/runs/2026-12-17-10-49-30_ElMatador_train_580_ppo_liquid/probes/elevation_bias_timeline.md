# Runs 580 and 579 — onset of the armed gun-elevation bias, deterministic probes

| | |
|---|---|
| saves | 580 save_7–save_11, 579 save_4–save_7 (save_K ≈ K × 27 k) |
| binary | `build/arenai_agent/arenai_agent_probe` built at `a4a15eba`; for 579, run with `--force`: the binary carries 580's episode cut (episode length only, no tensor change) |
| mode | deterministic (μ only, as in game), sides 550 and 1000, 4 episodes, GPU shared with training 580 |
| exports | `outputs/train_{580,579}_ppo_liquid/probes/save_K_side{550,1000}_det*` |

## Armed decisions: relative elevation median, share below −5°, μ canon_y median (armed / dry)

| run, save | side 550 | side 1000 |
|---|---|---|
| 580 s7 | −0.4° 0.31, 0.007 / 0.011 | −1.7° 0.34, 0.002 / 0.004 |
| 580 s8 | −3.1° 0.45, 0.039 / 0.005 | −9.0° 0.62, 0.036 / 0.012 |
| 580 s9 | −6.0° 0.53, 0.028 / 0.003 | −8.7° 0.60, 0.024 / 0.009 |
| 580 s10 | −4.6° 0.48, 0.045 / 0.026 | −15.2° 0.68, 0.071 / 0.025 |
| 580 s11 | −9.6° 0.59, 0.110 / 0.043 | −30.5° 0.80, 0.144 / 0.032 |
| 579 s4 | 2.8° 0.14, −0.002 / 0.002 | 1.1° 0.23, −0.016 / 0.003 |
| 579 s5 | 3.9° 0.20, 0.003 / 0.001 | 2.2° 0.17, −0.002 / −0.004 |
| 579 s6 | −3.2° 0.44, 0.033 / 0.006 | −5.9° 0.52, 0.027 / 0.011 |
| 579 s7 | −21.4° 0.64, 0.162 / 0.043 | −32.1° 0.66, 0.159 / 0.035 |

## CSV around the onset (per save interval)

| run, interval | α canon_y | Hc | kl | skip |
|---|---|---|---|---|
| 580 s5→s6 | 1.21e-4 | −0.29 | 0.023 | 0.010 |
| 580 s6→s7 | 1.00e-4 (floor) | −0.50 | 0.031 | 0.041 |
| 580 s7→s8 (onset) | 1.00e-4 | −0.59 | 0.032 | 0.079 |
| 579 s4→s5 | 1.63e-4 | +0.08 | 0.010 | 0.003 |
| 579 s5→s6 (onset) | 1.06e-4 | +0.12 | 0.010 | 0.003 |
| 579 s6→s7 | 1.00e-4 (floor) | −0.07 | 0.018 | 0.002 |

## Reading

- Onset: 580 between s7 and s8 (≈ 189–216 k), 579 between s5 and s6 (≈ 135–162 k); the bias then
  grows (580 s11 and 579 s7: −30 to −32° at side 1000). Armed μ canon_y carries it (0.14–0.16 armed
  vs 0.03–0.04 dry at the last save).
- Co-moves in both runs: the canon α at or reaching its floor 1e-4 at the onset. Not in both: the
  KL regime (580 skip 0.08, 579 skip 0.003), Hc (580 −0.59, 579 +0.12), the bin 1 opening (580
  95 k, 579 110 k). A lead, not a cause: the link from the α floor to a one-signed armed bias is
  not measured; onset dated to one save (27 k).

## 2026-12-18 — save_12, deterministic (GPU alone, binary `a4a15eba`, no inference diff)

| run, save | side 550 | side 1000 |
|---|---|---|
| 580 s12 | −2.9° 0.42, 0.003 / 0.028 | −5.8° 0.53, 0.014 / 0.030 |

The armed elevation comes back from −30.5° (s11) to −5.8° (s12, side 1000) as the stochastic armed
μ canon_y falls 0.082 → 0.016 (`elevation_mu_restoring.md`). Prediction « a permanent ≈ +0.03 bias
accumulates on the rate command into the s11 depth » refuted: the depth follows the μ peak of the
save. The s11 gun-down is a passing fluctuation, not a growing onset. Same probe: reserve emptied in
0.67 / 0.80 of tank-episodes, first empty at 8.0 / 9.7 s (sides 550 / 1000): the dump stands.
