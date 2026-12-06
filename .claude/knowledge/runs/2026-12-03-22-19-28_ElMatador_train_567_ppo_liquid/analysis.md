# train_567_ppo_liquid — CSV analysis at 250 k (running)

## Header

- Agent `ppo_liquid`, ElMatador. Launch 2026-12-03 22:19 → last row 2026-12-04 06:28, running.
  Final index 250 k (278 rows), 30.6 k steps/h, 0.98 M tank-steps/h.
- Effective commit `1d6d7c31` (high confidence): clean tree, CLion binary
  `cmake-build-release/…/arenai_agent_train` built 22:19:27 = launch, no commit after.

## What this run tests

vs 566 (`5b481cf0`): `579eab76` frontier-opening rule (`curriculum_plateau_window` 128) +
`1d6d7c31` geometric bins (edges 250 / 334 / 445 / 595 / 794 / 1059 / 1414). Two changes ⟹
confounded vs 566 (plan `frontier-curriculum` E4, P4 accepted knowingly). Everything else equal
to 566 / 565 (game shell rule, spaced spawn, $\lambda$ 0.95, final side 1414).
Hypothesis (E4): opening sides near → far removes 566's bootstrap and far-episode cost without
565's fixed bar $h > 0.34$.

## CSV reading

Rule at `1d6d7c31`: frontier $f$ opens $f+1$ iff bin $f$ holds $\ge 128$ episodes with ≥ 1 shell
and $\hat\beta_f(128) \le 0$ (slope of hit/shell vs global episode index); teacher
$p_b = 0.8\,|\hat\beta_b(32)|/\sum + 0.2/(f+1)$ over open bins.

| index (25 k slice) | 565 side / hit / kill | 566 side / hit / kill | 567 side / hit / kill |
|---|---|---|---|
| 50–75 k | 250 / 0.278 / 9.8 | 680 / 0.026 / 0.1 | 295 / 0.254 / 8.3 |
| 100–125 k | 250 / 0.326 / 13.2 | 635 / 0.069 / 0.7 | 337 / 0.279 / 10.4 |
| 150–175 k | 250 / 0.324 / 13.4 | 604 / 0.096 / 1.4 | 330 / 0.313 / 13.5 |
| 200–225 k | 250 / 0.344 / 14.6 | 529 / 0.125 / 2.4 | 336 / 0.352 / 16.7 |
| 225–250 k | 277 / 0.357 / 15.8 | — | 381 / 0.358 / 16.3 |

(`side` = mean of the per-row side; `hit` 16-episode window.)

- Bin 1 (334–445) opens at **105.2 k**; hit over the preceding 15 k 0.288. E4 CSV criterion
  (opening within 100–180 k, hit ≥ 0.28 before) **met**.
- 105–250 k: frontier stays at bin 1 (`p_bin_2..5` = 0). Teacher share of bin 1 0.30–0.80 per
  15 k window, 0.80 at 240–255 k.
- hit 0.281 (105–120 k) → 0.367 (240–255 k), rising beyond the window sd (0.007–0.02) at every
  15 k step except 120–135 k ⟹ bin-1 progress is still positive ⟹ $\hat\beta_1(128) > 0$ is the
  expected state, not a stall. ≈ 220 bin-1 episodes since 105 k (ep ≈ 25–43 s, half the share)
  ⟹ the 128-episode window is full since ≈ 190 k.
- ep 23 → 43 s, dry 0.84 → 0.61 (reserve held longer), miss 20–21 m (≈ 3–4 m above 565 at
  larger sides).
- 565 reached side 400 at 287 k (D milestone); 567 trains on sides up to 445 from 105 k.

Cross-reading (overview + `cross_windows.py` at 105 k and 225 k):
- 105 k (bin-1 opening): side mean 288 → 338; hit flat for one window (0.289 → 0.281) then
  rising; kill same; kl 0.021 → 0.024; skip 0.004 → 0.014 starting its rise; nothing else breaks.
- skip rises 0.014 (105 k) → 0.117 (180–225 k) → 0.084 (240–255 k); kl 0.023 → 0.031 → 0.028;
  clip 0.20 → 0.23. Same KL regime as 564 at that stage.
- α floored (1e-4) on dir / fire / zoom from ≈ 170 k, canon from ≈ 225–240 k; Hc 0.13 → −0.53;
  Hd 0.69 → 0.46, steepest at 180–225 k (0.578 → 0.468) — co-moves with the ep / dry shift
  (trigger narrowing, reserve kept). Leads, not causes.
- ev 0.81–0.84 steady (one −7.4 spike at 79 k, isolated).

## Diagnosis

Established:
- Curriculum progresses as coded: one opening (bin 1 at 105 k), no opening since because bin 1
  is still improving (hit +0.08 in 145 k). Not stuck by construction.
- vs 566: hit ×3 at equal index (0.31–0.35 vs 0.10–0.12 at 150–225 k) — 566's bootstrap /
  far-episode cost removed. Confounded (opening rule + geometric bins).
- vs 565: same hit / kill at equal index while playing larger sides (mean 330–380 vs 250–277);
  side 445 reached ≈ 180 k earlier than 565's D 400.

Within noise / undecided:
- Whether hit at side 334–445 equals 565's at 250 (CSV mixes bins; probe needed).
- When bin 2 opens: rough extrapolation from the plateau replay (125 k dwell at full share at
  side 250) and a ≈ 0.5–0.8 share ⟹ not before ≈ 280–350 k. Dwell time grows with each bin if
  each bin keeps progressing ⟹ reaching bin 5 (1059–1414) may take > 1 M index.

## Options (no decision) and markers

- Marker A: first row with `p_bin_2` > 0. Prediction (frontier rule sound): 280–350 k. If none
  by 400 k with hit flat (±0.01) over 300–400 k ⟹ the slope test is held open by noise /
  slow drift: replay `curriculum_frontier_replay.py` on bin-1 data (needs per-episode export).
- Marker B: probe save_7 (189 k) sides 250 / 444, 4 episodes (E4 second half, G7): confirmed if
  hit/shell ≥ 0.30 at 250 and > 0.15 at 444 (565 s7 0.333 / 0.186, 566 s7 0.243 / 0.119).
- Marker C: skip ≥ 0.1 and α floored — same regime as 564 / 565; watch if hit stalls with it.
- Game verdict: `game-match` once bin 3 opens, vs 565 s15 (M7) — no game claim before.
