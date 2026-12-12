# train_562_ppo_liquid

| | |
|---|---|
| machine | ElMatador |
| launch | 2026-12-01 00:47:16 |
| commit at launch | `48b3ac5f` — Merge branch 'refs/heads/worktree-agent-af98558c41ce7db9d' into develop |
| commits ≤ 90 min after | none |
| diff at launch | none (clean tree, run in progress) |
| raw data | `outputs/train_562_ppo_liquid` on ElMatador |

## Established facts

- Tests two confounded changes vs 561: scale-free aim potential (knee 15°, `68293724`+`f2d8f44e`) and end-to-end panorama encoder 1024×64 with a 4th conv block, mask learner removed (`c479beec`).
- At 334 k (D 800): curriculum pace identical to 561/557; fire lower than 561 at D 300–600 (1.05–1.37 vs 1.65–1.96); hit ≈ 561 to D 750 (0.178 vs 0.188), D 800 first rows 0.17 vs 0.23 and miss 70 m vs 56 m; ev 0.69–0.73, no KL regime.
- Knee potential read on the s12 probe export (2026-12-01, train rules, stochastic, sides 550 / 1000, column `aim_p`, scale 0.30):
  saturated by the maximum over every enemy in sight — nearest enemy < 60 m: P 0.27 with the gun within 5° of it, 0.20-0.21 with the
  gun 90-180° away from it (swing 0.07 = 0.23 of one hit, paid once: the shaping telescopes); CSV `aim_p` 0.237 at index 0 (untrained)
  vs 0.20-0.215 from 50 k to 407 k (not at equal D or equal living enemies).
- Same export, one-step shaped credit $\gamma P' - P$ vs closing of the yaw to the **nearest** enemy: correlation +0.56 / +0.15-0.18 /
  +0.06-0.07 with the gun 5-30° / 30-90° / 90-180° off it at < 60 m (mean credit of a > 5° closing step +0.017 / +0.004 / +0.0008);
  an enemy on the flank or behind at short range is not signalled by the potential. Gun > 90° off the nearest enemy on 37 % of
  decisions at < 60 m, within 5° on 16-17 % (uniform: 2.8 %).
- Refuted (same export): « the critic has absorbed the potential, so the shaping cancels in the advantage » — correlation of
  $\gamma P' - P$ with $\gamma V' - V$ is 0.00-0.01 beyond 100 m, +0.05-0.07 under 60 m (expected strongly negative); $|\gamma P' - P|$ > 0.01
  on 47-50 % of decisions (the sweep crosses peaks). `ev=48b3ac5f on=reward,loss,probe chk=c84d9dc6`
- Origin of the sweep, four measurements (`probes/sweep_origin.md`): turret oracle with the agent's trigger at s15 side 1000 gives
  ×2.1-2.7 hits with a 360° field and ×1.2-1.4 with 45° (the event reward pays turning to the nearest enemy anywhere; the sweep is
  a local optimum); sweep removed (`--detrend_canon_x_steps 30`) ÷5-7 hits (the sweep makes the alignments); panoramas swapped
  between tanks (`--swap_panorama`) leave the turret command and the time on target unchanged (the actor's turret does not use the
  panorama's bearings; hits −9 to −19 % at the noise floor); sweep speed grows continuously with D from s1 (tanh |μ| 0.12 at D 250 →
  0.72 at D 750) and precedes the trigger selectivity (ratio 1.1-1.5 to s4, 6.4 at s9); the short-range brake exists at s1 and plateaus.
- Credit replays at s15 (`probes/sweep_origin.md` §6): a turret gesture toward the nearest enemy (< 100 m) has no credit from the
  potential at the training λ 0.95 whatever the potential (−0.008 to +0.018); a nearest-enemy potential restores it only with a
  shorter horizon (λ 0.5-0.8: +0.04 to +0.10 in every bearing band, 90-180° included, vs ≤ 0.002 there for the code's maximum over
  enemies); trigger credit not lowered at λ 0.5-0.8 (+0.07 vs +0.04). 561 s33 (mask-trained encoder): turret toward the off-field
  nearest at 0.50-0.52.
- Actor panorama encoding decoded at s15 and s0 (`probes/sweep_origin.md` §5, linear, AUC): gun world heading 0.95 (s0 0.93), nearest
  enemy < 60 m vs > 200 m 0.50 (s0 0.49), side of the off-field nearest enemy 0.47-0.50 at every range (s0 0.51-0.52): at 405 k the
  actor's end-to-end panorama encoder carries the landscape and no enemy information, as an untrained one (third time after 554 / 555).
- Turret credit on the s12 / s15 exports (`turret_credit.py`, critic-free λ-return, events and events + shaping, armed decisions):
  correlation of the canon_x action noise with the return is +0.001 / −0.003 / −0.005 along the sweep (s12 side 1000, s15 sides
  1000 / 550) and within ±0.04 toward the nearest enemy in every distance × bearing cell (cell noise floor 0.007-0.03), no sign
  pattern, with or without the shaping: at these saves the learning signal neither maintains nor opposes the rotation — it was
  formed earlier (birth not yet located between s0 and s12).
- Probes s0 / s15 (405 k, D 900; `probes/save_15.md`): mean `aim_p` 0.20 at s0, s12 and s15 on sides 550 and 1000 — the
  shaping never raised it; the turret rotation is learned (μ canon_x ≈ 0 at s0, one direction on 89-92 % of decisions at s12 / s15,
  median |μ| 0.91 → 0.81); gun within 5° of a < 60 m enemy 3 % → 16-17 % → 19-22 %, 100-200 m 3 % at every save; beyond 30° off or
  beyond 100 m μ turns toward the nearest enemy at 0.50-0.59. s15 train-rule indicators: hit/shell 0.27 / 0.22, emptied 0.49 / 0.66.
- Probe s12 (324 k, D 750): trigger selective (p_al 0.89 / 0.85, p_off 0.06 / 0.05), canon σ wide (0.38 / 0.26 vs 557 s14 0.19 / 0.08), turret < 5° 0.08, hit/shell 0.19 / 0.12 vs 557 s14 (D 850) 0.28 / 0.17, reserve emptied 71-81 %.
