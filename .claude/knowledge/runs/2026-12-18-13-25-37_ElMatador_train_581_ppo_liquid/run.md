# train_581_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-18 13:25:37 |
| commit at launch | `81c34eae` — docs(plan): record idea A's training gate, run 581 judged at save_72 |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_581_ppo_liquid` on ElMatador |

## Established facts
- 2026-12-18, 40 k, code `965f9d26` (binary 13:25:36, later commits docs only): no kill in any 16-episode window;
  hit/shot 0.0018 at 0–10 k, 0.0006 at 30–40 k (580 at equal tank-steps, 20 k: 0.155–0.207); aim potential `phi`
  −0.477 → −0.421 and miss 123 → 113 m over the same span. Throughput 39.5 k index/h (16 tanks): save_72 ≈ 49 h,
  not the gate's 28–32 h. Detail: `analysis.md`.
- 2026-12-18, probe save_1 (27 k) vs save_0, sides 550 / 1000, binary `c22cd3d0` (no inference diff): no hit;
  reserve emptied by ≈ 3 s, episodes of 6–7 s; μ canon_y −0.26 (save_0 ≈ 0); shells landing per tank 7.0 → 2.6;
  turret < 5° 0.114 / 0.087 → 0.005 / 0.007. Detail: `probes/save_1.md`.
- 2026-12-18 16:00, hit signal at the start (`probes/hit_signal.md`): random policy 0.016–0.031 hits per tank-episode
  in 581's world against 0.539 in 580's (side 290, 32 tanks); 581 save_1 and save_3: 0–0.016, landed shells per side
  446–479 → 121–122; 580 save_1: 4.70.
- 2026-12-18 16:16, probe save_4 (108 k), sides 550 / 1000, rule set before reading (conclusive if hits per
  tank-episode above save_0's 0.031 / 0.016): 0 / 0 hits, landed shells 80 / 85 of 640, armed p_fire 0.45. Not
  conclusive: run stopped by the developer at 112 k (SIGINT), last save save_4.
