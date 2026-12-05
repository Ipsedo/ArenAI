# train_567_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-03 22:19:28 |
| commit at launch | `1d6d7c31` — feat(agent): use geometric spawn curriculum bins |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_567_ppo_liquid` on ElMatador |

## Established facts

- Single run of the frontier-opening curriculum (`579eab76`) + geometric bins (`1d6d7c31`), confounded vs 566 (plan E4). Effective commit `1d6d7c31` (binary built 22:19:27 = launch, clean tree).
- CSV 250 k: bin 1 (334–445) opened at 105.2 k with hit 0.288 over the 15 k before ⟹ E4 CSV criterion met; no further opening to 250 k while hit keeps rising 0.281 → 0.367 (105–255 k) ⟹ frontier held by positive bin-1 slope, not stalled. Hit ×3 vs 566 at equal index; ≈ 565 hit/kill at equal index on larger sides (mean 330–380 vs 250–277). skip 0.08–0.12 from 180 k, α floored, Hc −0.5. See `analysis.md`.
- Probe s7 (189 k) sides 250 / 444: hit/shell 0.382 / 0.239 vs 565 s7 0.333 / 0.186 and 566 s7 0.243 / 0.119 ⟹ E4 confirmed (≥ 0.30 / > 0.15); gain from the trigger (off-axis p_fire 0.27 vs 0.47) and narrower canon σ, turret < 5° equal at 250; reserve still emptied at 444 (91 %). One seed. See `probes/save_7.md`.
- Turret sweep s7 (one direction, sign of μ canon_x per tank-episode): 0.65 / 0.62 at 250 / 444 vs 0.55 for 565 s7 / 566 s7 (random 0.56), ≈ 564 s8 / 565 s15 (0.61–0.65), far from 562 (0.89–0.92).
- CSV 690 k (2026-12-04 16:52): bin 2 (445–595) opened at 375.8 k (prediction 280–350 k), bin 3 still closed. Episodes lengthen 24 s (0–105 k) → 44 s (105–375 k) → 105 s (375–690 k, up to 150 s) as fire drops 1.0 → 0.1–0.5 and Hd 0.45 → 0.19 ⟹ the episode-counted curriculum slows ×4: uniform phase after the bin-2 opening lasted ≈ 105 k (32 episodes), bin 2 holds ≈ 103 episodes at 690 k (< 128 for the plateau test). hit 0.38–0.42 at 555–690 k on sides 315–465 (mean), kill 17–21; Hc −0.85, skip 0.01–0.03.
- Probe s25 (675 k) sides 250 / 444 / 595: shell saving established — reserve emptied 0.31 / 0.53 / 0.72 (s7 0.63 / 0.91), first empty 15 s (s7 5–7 s), off-axis p_fire 0.02–0.05 (s7 0.26–0.27), hit/shell 0.481 / 0.408 / 0.342 (s7 0.382 / 0.239); but aligned p_fire 0.41 / 0.34 / 0.23 (deterministic 0.42 / 0.34 / 0.22), turret < 5° 0.34–0.39 (s7 0.44–0.53), sweep one-dir 0.70–0.76. See `probes/save_25.md`.
- Game match s25 vs 565 s15 (sides 1000 / 500, 8 matches, both played 2026-12-04): « canon bas » back (armed gun −8.3° / −5.7° vs +3.3° / +2.8°, armed < −5° 0.66 / 0.49 vs 0.20 / 0.16), dry at 10 s at side 1000 0.27 vs 0.14 (just beyond sds), combat equal or lower within sds ⟹ not better than 565 s15; probe shell saving does not carry into the game rule. See `matches/save_25.md`.
- Game trajectory s15 / s20 / s25 vs 565 s15: kills/tank flat (0.06–0.12 at 1000, 0.39–0.42 at 500) = 565 s15; « canon bas » from s15 (armed −3° vs +3°), deepest at s25 (−8°); s20 dries early (dry at 10 s 0.43 / 0.37); s15 best of 567 (armed at end 0.34 vs 0.19 at 1000). No game gain after s15. See `matches/trajectory.md`.
- Game match s32 (864 k, bin 3 opened 854 k) vs s25 / s15 / 565 s15: gun back up (armed −2.6° / −1.7°, < −5° 0.26 / 0.18 ≈ 565), aims more at side 500 (within 5° 0.35 vs 0.17), player dies earlier (6–8 s vs 15 s, small n), but dries fastest (dry at 30 s 0.67 / 0.77 vs 0.34 / 0.56, armed at end 0.07 / 0.03); kills flat. Agrees with the developer's s32 label on gun, aim, reserve. See `matches/save_32.md`.
- Match s32 replay with impact distance and sweep (`9cfdae6a`): hits the idle player more (10.8 / 13.1 vs 3.1 / 7.8 impacts) and from farther (pooled median 60 / 32 m vs 25 / 26 m) than 565 s15; no one-way sweep (0.63–0.66 ≈ 565), turret command slower (0.17 vs 0.21–0.24). Agrees with the s32 label on all five points; matches are not bit-reproducible on GPU.
- 2026-12-05 01:10 (s32, side 500, `--swap_panorama`, probes/save_32_swap_panorama.md): turret command (one sign 0.63 / 0.65) and turret<5° (0.58 ± 0.08 / 0.52 ± 0.09) unchanged ⟹ the actor's turret still does not read the panorama bearings (≡ 562 s15); hits/tank-s 0.27 → 0.19 within the episode spread, undecided; critic value sd 0.29 → 0.24; the stopped sweep is not panorama-driven.
- 2026-12-05 08:42 (panorama frame bench, probes/bench_panorama_frame.md): canon-frame vs chassis-fixed panorama, encoder from scratch by PG on 7 993 s32 panoramas: the ρ 1 control does not learn (0.47–0.61) ⟹ bench invalid, no frame verdict; low-ρ differences inside seed spread.
- 2026-12-05 09:50 (panorama frame bench, second run): exact gesture signal fits only 0.65 of training panoramas, low ρ collapses to a constant sign (loss linear and unbounded in μ) ⟹ still invalid; export and labels checked by eye.
