# train_570_ppo_liquid — probe save_36 vs save_19, side 500

- Run 570 (ppo_liquid), save_36 ≈ 985 k (bins 0–3 open), save_19 ≈ 513 k (bins 0–2 open).
- Binary `build/arenai_agent/arenai_agent_probe` at `3f813b7e`; run code `37d5f521`. Inference diff = clang-format reformat only (`afbc0a67`, verified with `git diff -w`) ⟹ launched with `--force`, compatible.
- Side 500, 4 episodes, stochastic, 32 tanks, economy 10 / 2 / 30 from config. GPU shared with the running training.
- Question (from the 985 k CSV reading): does `alpha_canon_y` off its floor since ≈ 680 k mean a gun-elevation drift toward « canon bas »? Decision rule written before: armed elevation < −3° and σ canon_y < s19 ⟹ drift; elevation ≈ s19 ⟹ no drift.

| measure | s19 | s36 |
|---|---|---|
| gun elevation armed, absolute (°, median) | −1.94 | **−1.77** |
| gun elevation armed, relative to chassis (°, median) | −0.83 | **+0.43** |
| share armed < −3° relative | 0.40 | **0.34** |
| σ canon_y p50 (all / armed) | 0.176 / 0.228 | 0.134 / 0.136 |
| σ canon_x p50 | 0.179 | 0.103 |
| turret<5° (per-episode range) | 0.536 (0.51–0.54) | **0.567** (0.52–0.68) |
| hit/shell (per-episode range) | 0.344 (0.34–0.42) | **0.374** (0.39–0.41) |
| trigger ratio / p_al / p_off | 14.2 / 0.708 / 0.050 | 15.3 / 0.697 / 0.046 |
| first empty reserve (s, median) / %emptied | 11.4 / 0.695 | **14.2 / 0.672** |
| shots/tank/s | 0.543 | 0.571 |
| median target distance (m) | 116.8 | 174.8 |

Armed = `can_fire`, reserve > 0, step ≥ 10 (elevation computed from the probe CSV with a scratch script; σ canon p50 all decisions from the probe summary). Aligned & close count n 42 / 13: the ratio is noise.

## Reading
- Verdict: **no « canon bas »** — armed elevation level (−1.8° absolute, +0.4° relative), share below −3° down. The drift prediction is refuted.
- Established: `alpha_canon_y` rising = σ canon_y narrowing (0.176 → 0.134, armed 0.228 → 0.136) below its entropy target, with μ canon_y centred (+0.03); σ canon_x narrows too (0.179 → 0.103) while `alpha_canon_x` stayed near floor.
- Within noise (4 episodes, ranges overlap): turret<5°, hit/shell, reserve timing, trigger selectivity — s36 ≥ s19 on each, none separated.
- Median target distance 175 vs 117 m at the same side: different engagement geometry (targets farther when aimed at), not interpreted.

## Next
- Game match s36 vs s19 (sides 1000 / 500) is the only test of « better »; this probe gives no reason to expect s36 worse on gun hold.
