# train_571_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-08 21:03:00 |
| commit at launch | `b38d906d` — feat(agent): cubic aim response |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_571_ppo_liquid` on ElMatador |

## Established facts
- 280 k (save_10): cubic aim response (`b38d906d`, single variable vs 570) learns slower — hit 0.077 / 0.136 / 0.204 vs 0.164 / 0.265 / 0.324 at 0–40 / 40–80 / 80–120 k, 570's bin-0 plateau 0.33 reached at ≈ 250 k; bin 1 at 261 k vs 164 k (seed spread 84 k); Hc positive ≈ 100 k longer; no collapse. Gun settling (the tested effect) not readable in the CSV — E5 probe at save 36. [analysis](analysis.md)
- 605 k (save_19 at 12:23): early stop not met — hit / kill/ep ≥ 570 at equal side (0.36 / 18.8 vs 0.34 / 14.5 at 350–450), but bin 2 at 583 k vs 352 k (delay 97 k → 231 k); KL regime from ≈ 345 k (Hc −0.31 → −0.71, skip 0.05 → 0.24 at 400–480 k vs 570 ≤ 0.07). [analysis](analysis.md)
- probe s19 true geometry vs 570 s19 (side 500): gun yaw motion 0.34° vs 3.25° per decision (gun settles), within 1° both 0.154 vs 0.089 at 60–100 m (E5 confirm bound 0.25 not met), median |yaw| 1.78° vs 1.97°; hit on nearest 0.58 vs 0.47 at 60–100 m, but half the shots on the nearest, turret < 5° 0.42 vs 0.53, off-axis trigger 0.115 vs 0.055, reserve empty at 5.4 vs 11.6 s, hit/shell 0.32 vs 0.37. [probe](probes/save_19_truegeom.md)
- 884 k (save_32): bin 3 still closed (570 617 k); at equal side hit / kill/ep ≥ 570 (0.35 / 18 vs 0.34 / 14.5) but miss 26–28 vs 21–22 m, rising 25 → 32 m from 600 k; second KL wave from 780 k (skip 0.17, Hc −0.89). [analysis](analysis.md)
- save_32: probe true geometry side 500 vs 570 s36 — E5 placement met early (gun motion 0.30° vs 2.45°, within 1° both 0.321 vs 0.127 at 60–100 m, 0.316 vs 0.085 at 100–150 m; hit both < 1° and clear 0.88 / 0.61 vs 0.79 / 0.51) but shots into terrain 0.29 vs 0.17 and off-axis trigger ×2; game vs 570 s36: reserve dumped sooner (dry at 10 s 0.37 / 0.37 vs 0.12 / 0.17), « canon bas » back (armed < −5° 0.40 / 0.30 vs 0.14 / 0.12), kills 0.14 / 0.48 vs 0.07 / 0.42 within sds. [probe](probes/save_32_truegeom.md) [match](matches/save_32.md)
