# train_558_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| user | samuel |
| launch | 2026-11-27 22:09:19 |
| commit at launch | `5f3a41fe` — feat(agent): supervise the main-view vision with an aim mask read by a spatial softmax |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_558_ppo_liquid` on ElMatador |

## Established facts

- Tests the aim-mask Feature (plan `2026-11-27_view-aim-mask.md`): 557 twin, vision CNN cut to 4 blocks + 1×1 mask head, trunk reads only $s=(\bar x,\bar y,\tanh(\max\ell/4))$. Single change vs 557 (config diff = the 4-block cut, part of the Feature).
- Curriculum D milestones identical to 556/557 (index-driven): equal index = equal D.
- s11 (~300 k, D 700-750) probe side 1000: stage 1 passes (AUC 0.98 at 100-200 m), aligned share 100-200 m 0.36 vs 557 s14 0.15. See `probes/save_11.md`, `analysis.md`.
- Curriculum stall (CSV, 2026-11-28 17:40, 1.31 M, save_48): D 900 at 404 k (as 557) but never 950; back to 700-800 from 700 k, 800 from 1.03 M. 557 reached D 1000 at 461 k. From 430 k: kill 23 → 15-16 (557 22-24 at D 950-1000), fire 1.4 → 0.2-0.6, Hd 0.33 → 0.07, Hc −1.27, skip 0.10; train hit 0.24-0.26 (≥ 557 0.25). Game not measured.
- Game match s11/s14/s21 vs 557 s11/s14 (`matches/save_21.md`): gun level (< −5° ≤ 0.08 vs 0.65-0.81), armed on target ×3-5; s21 holds reserve best (dry@10 s 0.05/0.12) but fires 5.4/12.9 shells/tank and kills 0.19 vs 0.38-0.39 at side 500; s11 dumps its reserve.
- Trigger collapse s14 → s21 (`probes/save_21.md`): p_fire aligned < 5° & < 40 m 0.63/0.56 → 0.19/0.18, deterministic aligned 0.42/0.17 → 0.08/0.025; aim improves (turret < 5° 0.23/0.17 → 0.29/0.25). The game passivity of s21 is the trigger, not the aim. Cause open.
