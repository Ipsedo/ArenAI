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
