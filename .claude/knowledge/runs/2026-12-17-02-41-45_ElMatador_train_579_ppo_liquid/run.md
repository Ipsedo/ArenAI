# train_579_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-17 02:41:45 |
| commit at launch | `ce348400` — fix(agent): restart the liquid state at episode starts in the chunk re-run |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_579_ppo_liquid` on ElMatador |

## Established facts
- 2026-12-18, game match save_5 / save_7 (`matches/save_5_save_7.md`): alive dry at 10 s 0.78 /
  0.79 at s5, 0.30 / 0.47 at s7 (sides 1000 / 500); gun armed −24.6 / −12.7° at s7 (+3.9 / +4.3° at
  s5). Without the episode cut of 580, the dump (s5) and the low gun (s7) are both present.
- 2026-12-18, deterministic probes s4–s7 (580's `probes/elevation_bias_timeline.md`): armed gun bias
  onset between s5 and s6 (side 1000 +2.2 → −5.9°), −32.1° at s7; canon α reaches 1e-4 at s5→s6.
