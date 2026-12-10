# 571 save_48 (1297 k) — game match vs 571 save_32 and 570 save_36

| setup | sides 1000 and 500, 8 matches each, seeds 0–7, deterministic, game shell economy, idle player; GPU shared with training 571; launch authorised (G7, « Match save_48 »), 2026-12-10 06:48–07:09. Binary: the `arenai_agent_match` of the throw-away worktree `b38d906d` used for save_32 (same instrument). Run folder: the scratchpad view of the save_32 match (`config.json` still missing from `outputs/train_571_ppo_liquid/`), `save_48` symlinked. References: `outputs/train_571_ppo_liquid/matches/save_32_side{1000,500}`, `outputs/train_570_ppo_liquid/matches/save_36_side{1000,500}` (same seeds). Frontier at save_48: bins 0–3 open (≤ 794 m), bin 4 closed. |
|---|---|

Mean ± sd over 8 matches (`match_metrics.py`), side 1000 / side 500.

| criterion | 571 s48 | 571 s32 | 570 s36 |
|---|---|---|---|
| armed within 5° of a target | 0.24 ± 0.08 / 0.20 ± 0.07 | 0.18 ± 0.08 / **0.25** ± 0.22 | **0.29 ± 0.07** / **0.25** ± 0.12 |
| first target < 5° (s, median) | **1.43 ± 0.20 / 1.38 ± 0.31** | 2.61 ± 0.76 / 1.43 ± 0.26 | 3.41 ± 1.63 / 1.87 ± 0.34 |
| alive dry at 10 s | 0.24 ± 0.12 / 0.30 ± 0.08 | 0.37 ± 0.12 / 0.37 ± 0.10 | **0.12 ± 0.09 / 0.17 ± 0.12** |
| alive dry at 30 s | 0.44 ± 0.13 / 0.58 ± 0.20 | 0.51 ± 0.21 / 0.60 ± 0.13 | **0.40 ± 0.10 / 0.51 ± 0.11** |
| alive dry at 120 s | 0.74 ± 0.10 / 0.73 ± 0.20 | 0.69 ± 0.21 / **0.65** ± 0.21 | **0.63** ± 0.13 / 0.71 ± 0.12 |
| armed at end / tanks | 0.12 ± 0.08 / 0.06 ± 0.05 | **0.23** ± 0.13 / **0.16** ± 0.10 | **0.23** ± 0.12 / 0.08 ± 0.07 |
| matches ending all_dry | 1/8 / 2/8 | **0/8 / 1/8** | **0/8** / 3/8 |
| player killed | 0.25 / 0.75 | **0.62 / 1.00** | 0.25 / 0.75 |
| player: first impact (s) | 21.1 (n 3) / 10.1 (n 6) | 13.8 (n 5) / **4.1** (n 8) | **7.1** (n 4) / 29.5 (n 8) |
| player: impacts from > 100 m | 0.00 / **0.34** | **0.20** / 0.07 | 0.00 / 0.26 |
| touches / tank | **2.07** ± 1.11 / 6.19 ± 1.04 | 1.95 ± 1.33 / 6.34 ± 2.03 | 1.52 ± 0.81 / **7.27** ± 1.52 |
| kills / tank | **0.16** ± 0.09 / **0.48** ± 0.08 | 0.14 ± 0.10 / **0.48** ± 0.14 | 0.07 ± 0.07 / 0.42 ± 0.08 |
| shells fired / tank | 12.4 / 19.1 | 11.6 / 18.9 | 10.5 / 21.6 |
| hit / shell | **0.16** / 0.32 | 0.15 / **0.33** | 0.14 / **0.33** |
| tanks without a hit | 0.83 ± 0.03 / 0.47 ± 0.07 | **0.82** ± 0.08 / 0.45 ± 0.14 | **0.82** ± 0.08 / **0.34** ± 0.10 |
| armed gun < −5° (« canon bas ») | **0.08 ± 0.10 / 0.06 ± 0.05** | 0.40 ± 0.21 / 0.30 ± 0.21 | 0.14 ± 0.09 / 0.12 ± 0.08 |
| gun elevation armed, median | +1.0° / +1.3° | −9.2° / −5.4° | −1.5° / −1.0° |
| sweep: one-direction share | 0.56 / 0.57 | 0.59 / 0.61 | **0.54 / 0.54** |
| turret \|command\| median | 0.01 / 0.02 | 0.02 / 0.03 | 0.13 / 0.15 |

Worse than the reference 570 s36, beyond both sds:
- « reste dangereux »: alive dry at 10 s 0.30 vs 0.17 at side 500 (gap 0.13, sds 0.08 / 0.12); at
  side 1000 0.24 vs 0.12 (gap = one sd of s48). Dry at 30 s above the reference at both sides,
  within sds. By the skill's rule: worse on « reste dangereux ».
- side 500: tanks without a hit 0.47 vs 0.34 (gap 0.13, sds 0.07 / 0.10).

Better than 570 s36, beyond both sds: first target within 5° sooner (1.43 vs 3.41 s at side
1000, 1.38 vs 1.87 s at side 500). At one sd: kills / tank at side 1000 0.16 vs 0.07.

Against 571 s32, beyond both sds: « canon bas » gone (armed gun < −5° 0.08 / 0.06 vs 0.40 / 0.30,
gun median +1° vs −9° / −5°); dry at 10 s 0.24 vs 0.37 at side 1000 (gap 0.13, sds 0.12 / 0.12 —
just beyond). Combat equal (kills 0.16 / 0.48 vs 0.14 / 0.48, hit / shell equal). Player killed
less often (0.25 / 0.75 vs 0.62 / 1.00, binary per match, n 8).

- Prediction of the developer's verdict: save_48 better than 571 save_32 (gun level, reserve held
  a little longer, same combat); against 570 save_36: not better — same combat within sds, gun
  level in both, save_48 dries sooner and finds its first target sooner. One seed.
- Trajectory: 571 is matched on two saves only (32, 48); the skill asks for ≥ 3.
- Labels check: no label on run 571. Labelled 567 s32 (« pas le canon baissé […] vide sa réserve
  très vite ») and 570 s36 are not re-ranked by this reading. Presets of `d4a4158e` ship 571
  save_25 (easy) and save_36 (medium); neither is matched and no verbatim verdict is recorded.
