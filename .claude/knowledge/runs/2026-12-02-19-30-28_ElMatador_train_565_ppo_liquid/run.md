# train_565_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-02 19:30:28 |
| commit at launch | `a925dac4` by author date (code ≡ `7530019f`); `55607970` reported by committer date, wrong: history rebased 2026-12-03 00:19 |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_565_ppo_liquid` on ElMatador |

## Established facts

- Single change vs 564: default final spawn side 1000 → 1414 (`7530019f`); it only caps the curriculum, so below D 1000 the run is a second sample of 564's code and config.
- CSV 406 k: D 300 / 350 / 400 at 232 / 259 / 287 k (564: 148 / 220 / 257 k) ⟹ milestone spread between two samples of the same code 84 k at D 300, 30 k at D 400.
- D 400 stall from 287 k, same signature as 564 (stalled 257–614 k): hit 0.34–0.36 and kill/ep 14.3–16.0 flat ($\rho$ 0.45–0.50), fire 0.97 → 0.61, ep 40 → 80 s, s 8 → 13 s, r ÷1.7 from longer episodes. See `analysis.md`.
- D 450 at 408 k (hit 0.37); run stopped at ≈ 423 k on 2026-12-03 by the developer, after Claude wrongly predicted it would not leave D 400.
- Probe s15 (≈ 405 k) at sides 400 / 707 / 1000 / 1414: kills per tank 0.54 / 0.12 / 0 / 0, hit/shell 0.374 / 0.199 / 0.047 / 0.012, reserve emptied 0.66 / 0.96 / 0.98 / 0.98, trigger selective at every side (off-axis 0.04–0.06). See `probes/save_15.md`.
- Probe s7 (189 k, D 250) at sides 250 / 444: hit/shell 0.333 / 0.186, p_al 0.82 / 0.79, emptied 0.82 / 0.98; reference of the 566 s7 probe. See `probes/save_7.md`.
