# 571 save_32 (884 k) — game match vs 570 save_36

| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 571; 2026-12-09 20:50–21:12. Binary: `arenai_agent_match` built in the throw-away worktree `b38d906d` (its only patch touches `aim_geometry` / `wreck_sightings`, not read by `match.cpp`). Run folder: scratchpad copy — `outputs/train_571_ppo_liquid/config.json` was missing at 20:49 (present for the 14:33 probes; not removed by Claude); config rebuilt from `analysis_summary.json` (06:44), `save_32` symlinked. Reference: `outputs/train_570_ppo_liquid/matches/save_36_side{1000,500}` (same seeds). |
|---|---|

Mean ± sd over 8 matches (`match_metrics.py`), side 1000 / side 500.

| criterion | 571 s32 | 570 s36 |
|---|---|---|
| alive dry at 10 s | 0.37 ± 0.12 / 0.37 ± 0.10 | **0.12 ± 0.09 / 0.17 ± 0.12** |
| alive dry at 30 s | 0.51 / 0.60 | **0.40 / 0.51** |
| armed within 5° of a target | 0.18 ± 0.08 / 0.25 | **0.29 ± 0.07** / 0.25 |
| kills / tank | **0.14 ± 0.10 / 0.48 ± 0.14** | 0.07 ± 0.07 / 0.42 ± 0.08 |
| touches / tank | **1.95 ± 1.33** / 6.34 | 1.52 ± 0.81 / **7.27** |
| hit / shell | 0.15 / 0.33 | 0.14 / 0.33 |
| player killed | 0.62 / 1.00 | 0.25 / 0.75 |
| player: 1st impact (s) | 13.8 / **4.1** | **7.1** / 29.5 |
| armed gun < −5° (« canon bas ») | 0.40 ± 0.21 / 0.30 ± 0.21 | **0.14 ± 0.09 / 0.12 ± 0.08** |
| gun elevation armed, median | −9.2° / −5.4° | **−1.5° / −1.0°** |
| turret \|command\| median | 0.02 / 0.03 | 0.13 / 0.15 |

- Beyond sds: reserve dumped sooner (dry at 10 s ×3 / ×2), « canon bas » back in deterministic
  play (armed gun < −5° ×3 / ×2.5, high match-to-match spread).
- Within sds: kills at side 1000 0.14 vs 0.07 (×2, one sd), side 500 0.48 vs 0.42; player killed
  more and sooner at side 500.
- Prediction of the developer's verdict: not better than 570 s36 — dries fast and holds the gun
  low; far combat maybe better, not established.
