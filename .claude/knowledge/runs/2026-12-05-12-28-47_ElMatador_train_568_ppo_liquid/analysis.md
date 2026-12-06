# train_568_ppo_liquid — CSV analysis at 104 k (early phase)

## Header

- Agent ppo_liquid, ElMatador, launched 2026-12-05 12:28:47, last row 15:49 (running), index 104.3 k,
  31.1 k steps/h (996 k tank-steps/h), saves 0–3 (`save_every` 27 k).
- Effective commit `801b4d17` (clean tree at launch, no later training commit) — confidence high.

## What this run tests

Single variable vs 567 (`1d6d7c31` → `801b4d17`, no other training-code change): the aim potential
shaping leaves the GAE and the critic (plan `2026-12-05_aim-potential-out-of-gae`, deleted by `801b4d17`):

$$\hat A_t = \operatorname{norm}\Big(\mathrm{GAE}_{\lambda=0.95}(\delta^{\text{event}})_t + c\,\frac{F_t}{\sigma_R}\Big),\quad
F_t = \gamma P_{t+1}(1-e_t) - P_t,\quad R_t = \mathrm{GAE}(\delta^{\text{event}})_t + V(s_t),\quad c = 100$$

567 had $r_t + F_t$ (scale 1) inside the GAE and the critic. Config diff: `aim_shaping_scale` 100 only.
Hypothesis (plan): one-step credit for turning toward an enemy makes the panorama encode enemies and the
turret read it. One seed. Decision points of the plan: swap-panorama probe + bearing decoding + game match
at the save of 567 s25's index (≈ 675 k), then s32.

## CSV reading (all at frontier = bin 0, side ≈ 285–300 both runs, so equal index = equal D)

| window (k) | hit 567 / 568 | kill/ep | fire | dry | miss m | kl | skip | Hc | aim_p |
|---|---|---|---|---|---|---|---|---|---|
| 15–30 | 0.155 / **0.270** | 2.75 / **9.58** | 0.64 / 0.86 | 0.82 / **0.75** | 23.1 / **21.8** | 0.009 / 0.029 | 0 / 0.027 | 0.01 / −0.12 | 0.191 / 0.199 |
| 50–70 | 0.251 / **0.310** | 8.07 / **13.7** | 0.92 / 1.14 | 0.76 / **0.69** | **21.1** / 22.8 | 0.015 / 0.033 | 0.000 / 0.059 | −0.06 / −0.29 | 0.191 / 0.203 |
| 90–105 | 0.288 / **0.337** | 11.0 / **16.5** | 0.99 / 1.16 | 0.75 / **0.70** | **19.6** / 22.4 | 0.021 / 0.035 | 0.004 / 0.111 | −0.21 / −0.38 | 0.192 / 0.203 |

- Breaks: 0–15 k → 15–30 k hit 0.144 → 0.270 (sd 0.006 after); kl and skip climb from 15 k and keep
  rising (skip 0.027 → 0.111); Hc falls linearly to −0.38 by 86 k then flat; `alpha_canon_x` stops
  decreasing at ≈ 67 k (min 5.7e-4) and rises to 6.3e-4 at 104 k, the five other α keep decaying
  (2.8–4.1e-4). In 567 both canon α decayed monotonically to the 1e-4 floor at 250 k (2.6e-4 at 100 k).
- `ev` 0.85 vs 0.82 (567, now the critic fits the event return only).
- Curriculum: no bin-1 opening at 104 k (567: 105.2 k). Rule: open iff bin-0 hit/shell slope over 128
  episodes ≤ 0; 568's hit is still rising (0.315 → 0.337 over 60–105 k).

## Diagnosis

- Established (code-imposed): the critic no longer carries the shaping; `aim_p` and `ev` stay sane, no NaN.
- Established (beyond window sd, one seed): `alpha_canon_x` turned up at ≈ 67 k ⟹ turret-yaw entropy
  under its target −1 per dim, which never happened in 567's first 250 k. The dense $cF$ term acts
  on the turret yaw — the direction the plan wanted — and pushes its σ down early.
- Within noise (one seed; seed spread 564/565 = 84 k at D 300): faster bin-0 learning (hit +0.05–0.11,
  kill/ep ×1.5 at equal index). Lead, not effect.
- Optimisation regime differs: kl ×1.7, skip ×25 at 90–105 k — the KL regime 567 reached at ≈ 180 k is
  here from ≈ 30 k. Lead: $cF/\sigma_R$ adds per-step advantage mass (plan: 2.6× the shot advantage sd at
  c 100) concentrated on the turret.
- Undecided (CSV blind): whether the panorama is read. Miss distance is not better (22.4 vs 19.6 m).

## Options (no decision) and markers

- Early swap-panorama probe at save_3 (≈ 81 k) vs 567 save_3, side 500 (G7, ≈ 0.7 h each). Prediction
  if the shaping works: turret<5° / one-sign command change beyond episode spread already at s3; if
  unchanged: no early evidence, wait for the plan's s25 read.
- Marker A: first `p_bin_1` > 0. Hit still rising delays it; if none by 200 k with hit flat ±0.01
  over 150–200 k ⟹ curriculum slope test held open by drift.
- Marker B: `alpha_canon_x` — sustained rise toward 1e-3 = turret-yaw σ fighting the entropy target
  (σ collapse risk on that dim); probe canon σ at the next probe.
- Marker C: skip > 0.2 ⟹ updates mostly skipped (KL regime eating the budget).
- Plan read point: save ≈ 25 (≈ 675 k) expected ≈ 10:15 on 2026-12-06 at 31.1 k steps/h.

## Update at 306 k (2026-12-05 21:44, running, save_11)

| window | side 567 / 568 | hit | kill/ep | fire | ep s | Hd | skip | α canon_x | α canon_y |
|---|---|---|---|---|---|---|---|---|---|
| 150–180 k | 332 / 314 | 0.313 / 0.351 | 13.6 / 17.4 | 0.96 / 1.42 | 29 / 23 | 0.58 / 0.65 | 0.08 / 0.12 | 1.5e-4 / 8.2e-4 | 1.4e-4 / 3.3e-4 |
| 240–270 k | 357 / 434 | 0.368 / 0.330 | 17.0 / 15.7 | 0.92 / 1.14 | 41 / 24 | 0.46 / 0.58 | 0.07 / 0.17 | 1.0e-4 / 2.3e-3 | 1.0e-4 / 7.6e-4 |
| 300–330 k | 340 / 424 | 0.404 / 0.353 | 19.5 / 16.7 | 0.69 / 1.39 | 64 / 25 | 0.37 / 0.58 | 0.07 / 0.17 | 1.0e-4 / 3.3e-3 | 1.0e-4 / 1.2e-3 |

- Curriculum ahead of 567: bin 1 at 134.9 k (567 105.2 k), **bin 2 at 224.8 k (567 375.8 k)**; teacher share of bin 2
  0.41–0.53 over 245–306 k, side 424 vs 340. Hit 0.35 on sides +25 % larger; not comparable at equal side.
- **567's episode-lengthening regime absent**: episodes 24–25 s (567 41 → 64 s), fire 1.39 vs 0.69, Hd 0.58 vs 0.37 at
  300–330 k. Hd stays at the zoom entropy (probe s7: p_zoom 0.71 ⟹ 0.60).
- **Turret-yaw entropy pressure runaway**: α canon_x rises monotonically from ≈ 130 k to 3.3e-3 (×3.3 its init, ×33
  567's floor), α canon_y follows from ≈ 150 k (1.2e-3); the entropy target ($-1$ per dim) is not restored while
  α grows ⟹ the turret σ pull from $cF$ outweighs the entropy bonus. Hc −0.62. skip 0.165 (KL regime, 1/6 of
  minibatches skipped). Undecided without a probe: actual σ canon at save_11 (s7: 0.056).
- Miss 28–31 m vs 21–22 m in 567: larger sides, confounded.
- Markers: α canon_x growth rate (3.3e-3 at 306 k; ×1.4 per 30 k) — a plateau means σ restored; continued growth
  ⟹ entropy term dominates the turret's gradient. skip > 0.2 ⟹ KL budget eaten.

## Update at 442 k (2026-12-06 01:27, running, save_16, 34.1 k steps/h)

| window 400–442 k | side | hit | kill/ep | fire | ep s | dry | miss m | Hd | Hc | skip | α canon_x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 567 | 402 | 0.386 | 18.5 | 0.38 | 102 | 0.72 | 25.4 | 0.35 | −0.43 | 0.020 | 1.0e-4 |
| 568 | 396 | 0.382 | 18.6 | 1.33 | 27 | 0.65 | 26.3 | 0.56 | −0.55 | 0.156 | 5.9e-3 |

- At equal index **and equal mean side** (≈ 400) hit and kill/ep are identical (within one window sd) — 568's earlier
  lead (bin 2 at 225 k vs 376 k) did not turn into a better train-rule outcome at 400–442 k.
- Regimes differ: 568 keeps 27 s episodes and fire 1.33 (567: 102 s, 0.38, Hd 0.35 = shell-saving / stingy trigger
  regime). 568 dry 0.65 vs 0.72 despite 3.5× fire.
- Break at ≈ 370 k: teacher refocuses on bin 0 (p_bin_0 0.17 → 0.51, side 398 → 369) while hit 0.385 → 0.414,
  kill 18.9 → 21.0, Hc −0.73 → −0.61, r_rcv more negative; α canon_x pauses (5.4–5.5e-3 over 370–415 k) then resumes
  (5.9e-3). Hit rise co-moves with the smaller side ⟹ not attributable to skill. α canon_y keeps rising (3.4e-3).
- Bin 3 still closed at 442 k (frontier at bin 2 since 225 k, 217 k). skip 0.15–0.19 (KL regime, < 0.2 marker C).
- α canon_x/y: monotonic growth ×59 / ×34 567's floor; σ canon stalemate (probe s11) — re-check σ canon at s16.
