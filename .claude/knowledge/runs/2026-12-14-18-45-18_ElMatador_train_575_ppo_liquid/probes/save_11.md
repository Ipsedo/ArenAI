# Run 575, save_11 — probe at the decision save (side 500), vs 574 save_11

| | |
|---|---|
| save | save_11, index ≈ 297 k, bin 1 opening at this index (side ≈ 290 trained; side 500 never seen) |
| binary | `build/arenai_agent/arenai_agent_probe` built 2026-12-14 18:28 (dated `7ce5c712`, pays the run's reward, see `save_2.md`); `--force` |
| setup | side 500, 32 episodes, 32 tanks, sampled actions, economy 10 / 2 / 30, CUDA, GPU shared with training 575; 07:41–07:49 (2026-12-15) |
| reference | 574 save_11 (equal index, 8 episodes, binary `bae7df27`: no virtual term in its exports) |

## Against 574 save_11 (train rules, per-episode mean ± sd)

| | 575 s11 | 574 s11 |
|---|---|---|
| hit / shell ↑ | 0.250 ± 0.043 | **0.299** ± 0.026 |
| hit / shell at 0–60 / 60–100 / 100–150 m ↑ | 0.62 / 0.43 / 0.15 | **0.74 / 0.60 / 0.32** |
| hit / shell at 150–250 / ≥ 250 m ↑ | 0.083 / **0.108** | 0.082 / 0.094 |
| median angle at fire under 100 m ↓ | 2.2° / 2.4° | **1.3° / 1.3°** |
| reserve emptied by 10 s / 30 s ↓ | 0.643 / 0.817 | **0.461 / 0.668** |
| first empty reserve, median (s) ↑ | 5.4 ± 0.7 | **8.2** ± 1.3 |
| off-field enemy turned within 3 s (`gesture_visits.py`) ↑ | **0.163** ± 0.049 | 0.064 ± 0.013 |
| armed p_fire within 5° and 40 m ↑ | **0.844** ± 0.116 | 0.476 ± 0.146 |
| armed p_fire ≥ 20° off axis ↓ | 0.168 ± 0.036 | 0.160 ± 0.043 |
| gun relative elevation < −5° ↓ | 0.506 ± 0.012 | **0.197** ± 0.020 |

Summary line: turret < 5° 0.340, σ canon x / y 0.319 / 0.210, mean μ canon x / y +0.196 / +0.182, disarmed 0.596.

## Low gun

Convention checked on this export: a positive `canon_y` command lowers the gun (corr of the cubed command with the
next change of relative elevation −0.59).

- Gun more than 20° under the chassis axis on 0.313 ± 0.013 of decisions (save_2 0.012, save_9 0.122, save_15
  0.077; mechanical range seen −49° … +44°). 0.48 of tank-episodes reach it, first entry at a median 6.3 s, 0.41
  of them dry at entry.
- Absorbing: below −20° at t ⟹ still below at t + 5 s 0.77; above −5° at t ⟹ below −20° at t + 5 s 0.046.
- Mean commanded pitch by state (°/decision, + = down): gun above 0° +0.30, −5 … 0° −0.05, −20 … −5° −0.09, below
  −20° **+2.98**; on the floor of the virtual shell +1.73, on its slope +0.21; armed +0.81, dry +1.09.
- Not paid: with the gun below −20° the virtual shell sits at its floor (dry −0.89e-3 per decision vs +1.4e-3 …
  +2.7e-3 above −20°) and the critic's value is the lowest of the four elevation bands (dry −0.08 vs +0.02 …
  +0.05; armed −0.13 vs +0.09 … +0.22). Received and death are about half there (dry: −0.47e-3 and −0.39e-3 vs
  −1.0e-3 … −1.2e-3 and −0.66e-3 … −0.87e-3), under the virtual shell's loss.
- Cause not established. Rivals named: a command left free where the bell is flat, which ends at the mechanical
  stop in pitch; a credit for the hits not received with the gun down. Unmeasured link: the advantage of raising
  against lowering the gun from below −20°.

Bell-shape and off-axis readings across saves: `save_15.md`.
