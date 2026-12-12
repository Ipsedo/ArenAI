# Run 570, save_36 — does the actor's height fold drop what its panorama convolutions carry? (side 500)

| field | value |
|---|---|
| question | the developer, 2026-12-12, on the unlaid gun of 571 s48: « je me dis que c'est peut être le pb cette réduction si on ne l'a pas testé » (the height reduction of `PanoramaEncoder`: 4 stride-2 blocks 64 → 4 rows, then the learned fold, a 4 × 1 convolution to 4 channels + SiLU) |
| already tested, supervised | aggregation bench 2026-11-26 (max / mean / none equal at convergence, 0.95 / 0.96 / 0.90); the current fold, read after it: 0.92 / 0.93 / 0.81 (567 `bench_panorama_capacity.md`); half resolution: plateau under 100 m (same note). Never tested on a trained actor of the current design |
| data | existing dense export `probes/pano36/s36` (8 ep., 48 882 panoramas every 3 decisions, panorama features every decision), `save_36/actor.pt` |
| instrument | `.claude/skills/rl-hypothesis/scripts/panorama_fold_decoding.py <actor.pt> <prefix>`: the actor's panorama encoder rebuilt in Python from the checkpoint; side (left / right) of the nearest living enemy, \|yaw\| 30–150°, step ≥ 10, leave-one-episode-out, Adam 2 000 steps of 512, L2 1e-3 for every reader. « actor fold » = linear reader of the 256 values after the fold; « refit fold k » = a fold refitted for the task on the map before the fold (64 channels × 4 rows per column → k channels, SiLU, shared by the 64 columns) + linear reader |
| known answers | (1) linear reader on every exported feature row: 0.798 / 0.682 / 0.666 for the recorded 0.782 / 0.692 / 0.656 (`save_36_far.md`); (2) rebuilt encoder vs exported features on the 48 882 panoramas: correlation 1.00000, max gap 0.009. Both passed |
| rule (written before) | refit fold 4 − actor fold ≥ 0.05 AUC in a band ⟹ the map carries the side and the actor's fold drops it; ≤ 0.02 in every band ⟹ the loss is upstream of the fold; between ⟹ undecided |
| runs | 2026-12-12, launches authorised (G7). 03:35 first run **invalid** (37 s): readers trained 5 epochs = 15–110 steps, actor fold 0.603 under 60 m against 0.782 recorded ⟹ stopped by the known answer, budget changed to a fixed 2 000 steps. 03:37–03:39 corrected run (101 s), GPU free |

AUC, pooled out-of-fold (range over the 8 held-out episodes), rows with a panorama:

| band | n | actor fold | refit fold 4 | refit fold 32 | refit 4 − actor |
|---|---|---|---|---|---|
| 0–60 m | 2 198 | 0.801 (0.75–0.89) | 0.823 (0.77–0.95) | 0.789 (0.73–0.93) | +0.022 |
| 60–100 m | 10 622 | 0.684 (0.40–0.75) | 0.637 (0.42–0.88) | 0.669 (0.56–0.83) | −0.047 |
| 100–200 m | 11 512 | 0.666 (0.46–0.89) | 0.667 (0.48–0.76) | 0.619 (0.54–0.74) | +0.001 |

- By the rule: **loss upstream of the fold at 60–200 m** (≤ 0.02); under 60 m +0.022, 0.002 inside the undecided zone. No refit reader beats the actor's fold by 0.05 anywhere; the two refit readers differ from each other by 0.03–0.05 in both directions ⟹ that is the reader's noise, and +0.022 is inside it.
- ⟹ in the trained actor the 4 × 64 map before the fold holds no more of the enemy's side than the 256 values after it: the fold is not where the information is lost; the convolutions do not extract it (supervised, the same encoder reaches 0.92 / 0.93 / 0.81).
- Verdict for « the height reduction is the problem » (M6): **discarded** — not a ceiling supervised (three benches), not the losing stage in the trained actor (this note).
- Limits: no positive control (no case where the map is known to carry more than the fold's output), so a loss under ≈ 0.05 AUC is not excluded; refit readers are fitted on 7 episodes (they fall below the actor's fold at 60–100 m: not a strict upper bound); the vertical strides of the blocks are not separated from the fold here (the resolution bench covers them: half resolution costs ≤ 0.006 under 100 m); one checkpoint, 570 not 571; side of the nearest enemy only. Indicator under train rules, no game outcome. No remedy proposed (M6).
