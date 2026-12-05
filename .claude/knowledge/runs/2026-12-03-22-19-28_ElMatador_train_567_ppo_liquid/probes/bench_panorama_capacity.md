# Bench: capacity of the agent's PanoramaEncoder under a strong supervised signal (567 save_32 export)

| field | value |
|---|---|
| question | the actor's panorama does not steer the turret (562 s15, 567 s32 swap). Is the cause upstream of the learning signal (pixels + architecture cannot carry the side of an off-field enemy) or the signal itself? |
| data | `features/save_32_side500_panoramas.bin` (s32, side 500, 8 episodes, every 5 decisions); off-field (\|yaw\| ≥ 40°) nearest < 200 m: train 7 993 (episodes 0–5, right 0.409), test 2 241 (episodes 6–7, right 0.444, majority 0.556) |
| bench | `.claude/skills/rl-hypothesis/scripts/bench_panorama_capacity.py`: agent's PanoramaEncoder from scratch + linear readout on the 256 values, BCE on the side; control = encoder frozen at random init, readout only; Adam 1e-3, batch 128, 30 epochs, 3 seeds |
| run | 2026-12-05 10:14–10:22, GPU shared with a training |
| rule (written before) | trained test ≥ 0.85 below 100 m ⟹ representation possible, bottleneck = learning signal; ≤ 0.65 ⟹ perception blocks first |

Test accuracy at epoch 30 (seeds 0 / 1 / 2), bands 0–60 / 60–100 / 100–200 m (n 518 / 1024 / 699).

| condition | train acc | 0–60 m | 60–100 m | 100–200 m |
|---|---|---|---|---|
| trained | 0.94 / 1.00 / 1.00 | 0.53 / 0.79 / 0.80 | 0.58 / 0.68 / 0.66 | 0.54 / 0.62 / 0.64 |
| frozen (random) | 0.65–0.69 | 0.48–0.61 | 0.53–0.54 | 0.55–0.57 |

- **Undecided, between the two predictions**: the trained encoder memorises its training panoramas (train 1.00 from epoch 15) and generalises to 0.66–0.80 under 100 m in 2 seeds of 3, 0.53–0.58 in the third; 100–200 m at most 0.64 (majority 0.556).
- Confounds not separated: (a) data — 6 training episodes, successive exports near duplicates, effective sample ≪ 7 993; (b) label — side of the *nearest* enemy only, while other enemies in the panorama carry no label (the 2026-11-26 bench used one label per bearing column on 19 200 panoramas and reached AUC 0.95 under 100 m at 512×32).
- Random features hold no side information (frozen ≈ majority) ⟹ any panorama reading must be learned.

## Dense labels per bearing column (2026-12-05 10:39–11:03)

| field | value |
|---|---|
| data | new probe export (header v2: every tank's alive flag and position), s32, side 500, 20 episodes, every 10 decisions: 29 082 panoramas (`features/save_32_side500_panoramas_v2.bin`); train episodes 0–14 (20 055), test 15–19 (9 027) |
| labels | per encoder column (64 × 5.6°): a living enemy < 200 m has its bearing there, line of sight not checked; bearings from positions match the exported nearest yaw at 0.85° median (validation episode 1.0°, p90 3.9°) |
| bench | `bench_panorama_columns.py`: agent's PanoramaEncoder from scratch + readout shared by the 64 columns (1×1 over the 4 fold channels), BCE; control = frozen random encoder; 20 epochs, 3 seeds |
| rule (written before) | trained AUC ≥ 0.9 below 100 m ⟹ pixels + architecture locate enemies, bottleneck = learning signal; ≤ 0.7 ⟹ perception blocks |

Test AUC (enemy column vs empty column), seeds 0 / 1 / 2, best epoch (5–10) and epoch 20; positive columns n 3 790 / 7 356 / 32 305 / 65 152.

| condition | 0–60 m | 60–100 m | 100–200 m | 200–400 m |
|---|---|---|---|---|
| trained, epoch 5–10 | 0.91–0.93 | 0.93–0.94 | 0.80–0.81 | 0.62 |
| trained, epoch 20 | 0.89–0.91 | 0.92–0.93 | 0.79 | 0.61 |
| frozen (random) | 0.53–0.61 | 0.53–0.55 | 0.51 | 0.50–0.51 |

- **Confirmed: the encoder can locate enemies by bearing** (AUC 0.93 below 100 m after 5 epochs ≈ 100 k labelled panoramas), ≡ the 2026-11-26 bench at 512×32; the ceiling is under 1 since hidden enemies are labelled. Beyond 100 m it weakens (0.80, 0.62 beyond 200 m).
- The single-target side bench above was undecided from its label and data, not from capacity.
- With the turret credit at noise level under the run's λ 0.95 (run.md, same day), the blocking link of the chain is the learning signal, not perception.
