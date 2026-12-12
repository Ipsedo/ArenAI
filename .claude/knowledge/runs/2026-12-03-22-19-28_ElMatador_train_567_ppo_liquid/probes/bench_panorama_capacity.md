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

## Resolution isolated: native against half and quarter (2026-12-12 03:12–03:20)

Asked by the developer on 571 s48 (« le panorama ne manque-t-il pas de résolution verticale et horizontale ? quitte à ajouter plus de conv »). Launch authorised (G7, « Lancer le banc »), GPU free.

| field | value |
|---|---|
| data, labels, split | as the dense bench above (`save_32_side500_panoramas_v2.bin`, train 20 055 / test 9 027) |
| bench | `bench_panorama_columns.py … --pool 1 2 4 --conditions trained --seeds 3 --epochs 10` (6 min 25 s): the panorama averaged over k × k blocks and repeated back to 1024 × 64 — same framing, same encoder, 1/k of the pixels per side (k = 2 ≡ 512 × 32, k = 4 ≡ 256 × 16) |
| known-answer run first | native, seed 0, 5 epochs (22 s): 0.934 / 0.937 / 0.805 / 0.620 = the 2026-12-05 values ⟹ passed |
| rule (written before) | AUC at half lower than native by ≥ 0.05 in a band under 200 m ⟹ resolution still counts, a doubling deserves a test; < 0.02 in every band ⟹ plateau, lever discarded; between ⟹ undecided |
| output | `outputs/train_567_ppo_liquid/features/bench_columns_pool.{csv,log}` |

Test AUC at epoch 10, mean over 3 seeds (sd ≤ 0.011; epoch 5 and best epoch within 0.006 of these):

| pixels | 0–60 m | 60–100 m | 100–200 m | 200–400 m |
|---|---|---|---|---|
| native 1024 × 64 (0.35°/px wide, 0.44°/px high) | 0.917 | 0.934 | 0.807 | 0.624 |
| half | 0.916 | 0.928 | 0.787 | 0.622 |
| quarter | 0.888 | 0.896 | 0.763 | 0.617 |
| native − half | +0.001 | +0.006 | +0.020 | +0.002 |
| half − quarter | +0.028 | +0.032 | +0.024 | +0.005 |

- **Under 100 m: plateau** — halving the pixels costs ≤ 0.006 AUC (seed sd 0.002–0.011); the knee is between quarter and half. An 8 m tank spans 22 / 13 px at 60 / 100 m at native.
- **100–200 m: at the rule's threshold, undecided as written** — native − half = +0.020 (0.019 at the best epoch; ≈ 5 seed-sd, a real slope), the same step as half − quarter (+0.024): ≈ 0.02 AUC per doubling, not flattening, against a ceiling held under 1 by hidden enemies labelled positive (line of sight not checked). A doubling to 2048 × 128 is not measured; extrapolating the slope gives ≈ +0.02 there.
- **200–400 m: flat at 0.62** at every resolution: not a resolution limit in this range (labels dominated by hidden enemies, or signal absent).
- Against the actor: 570 s36 reads the side of the nearest enemy at 0.78 / 0.69 / 0.66 (`save_36_far.md`, a neighbouring task) where this supervised encoder locates at 0.92 / 0.93 / 0.81 — the gap to the supervised reading (0.14–0.24) is 7–12 × the 0.02 a doubling would buy at 100–200 m, and it buys nothing under 100 m.
- Verdict for the lever « more panorama resolution + one more convolution » (M6): **discarded under 100 m** (plateau); **undecided at 100–200 m by the rule**, effect size ≈ 0.02 AUC per doubling. Halving test only — it does not double; supervised detection, not the policy; one export (567 s32, side 500).
