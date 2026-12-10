# train_571_ppo_liquid — CSV analysis at 280 k

| | |
|---|---|
| agent | ppo_liquid, 32 tanks |
| launch → last row | 2026-12-08 21:03 → 2026-12-09 06:44, **running** |
| final index | 280 k (save_10), 28.8 k steps/h |
| effective commit | `b38d906d` feat(agent): cubic aim response — high confidence (clean tree at launch, binary built 21:03:00, 2 min after the commit, config = defaults) |

## What this run tests

570 + cubic aim response $j = a^3$ on canon_x / canon_y in `TorchAction::to_actions()` (single
variable; config identical to 570; the long commit list of the script's diff is history
re-merged on master, the only training-path change is `torch_types.cpp`). Plan protocol E5
(validated 2026-12-08): decision at save 36 on true-geometry probes (gun yaw motion < 1.2° per
decision **and** both errors within 1° on > 0.25 at 60–100 m ⟹ confirmed; ≥ 2° and ≤ 0.15 ⟹
refuted), early stop if curriculum or hit collapses against 570 at equal index (read at save 19).

## CSV reading (train rules, equal index vs 570)

| index | hit 570 / 571 | kill/ep 570 / 571 | side 570 / 571 | Hc 570 / 571 | skip 570 / 571 |
|---|---|---|---|---|---|
| 0–40 k | **0.164** / 0.077 | **3.8** / 1.3 | 290 / 290 | +0.04 / +0.08 | 0 / 0 |
| 40–80 k | **0.265** / 0.136 | **8.8** / 3.5 | 289 / 285 | −0.02 / +0.10 | 0 / 0 |
| 80–120 k | **0.324** / 0.204 | **13.3** / 6.4 | 283 / 294 | −0.15 / +0.11 | 0 / 0 |
| 120–160 k | **0.349** / 0.242 | **15.9** / 8.8 | 286 / 290 | −0.37 / +0.02 | 0.012 / 0 |
| 160–200 k | 0.325 / 0.284 | 13.6 / 11.5 | 337 / 298 | −0.34 / −0.04 | 0.035 / 0.005 |
| 200–240 k | 0.335 / 0.322 | 13.7 / **14.7** | 354 / 291 | −0.31 / −0.11 | 0.041 / 0.009 |
| 240–280 k | 0.333 / 0.334 | 13.3 / **16.4** | 360 / 318 | −0.27 / −0.27 | 0.025 / 0.021 |

- Bin 1 opens at 261 k (570 164 k, 568 135 k, 567 105 k): ≈ 97 k behind 570. Seed spread
  measured in the lineage: 84 k at D 300 (564 vs 565) ⟹ delay at the edge of the noise floor,
  one seed.
- Learning is slower from the start (hit 0.077 vs 0.164 at 0–40 k) and catches 570's bin-0
  plateau (0.33) at ≈ 250 k instead of ≈ 100 k. Not a collapse: early-stop condition not met.
- Hc stays positive ≈ 100 k longer than 570 (α at floor from 146 k in both): sampled σ of the
  aim heads can stay wide since $a^3$ attenuates its effect.
- miss 1–2 m above 570 at equal hit level (20.5–22.5 vs 19–20.7) — within window sd.
- Break at ≈ 240–260 k: skip 0.005 → 0.038, kl 0.022 → 0.031, Hc −0.11 → −0.29, Hd 0.60 → 0.51,
  bin 1 opens, miss rises 20.7 → 23 m (larger sides). Same KL regime 570 entered at 120–160 k.

## Diagnosis

- Established: the cubic response delays learning (≈ 80–100 k at equal hit), consistent with the
  mechanism — with $\sigma = 0.3$ at init, $\mathbb E|a^3| \ll \mathbb E|a|$: the turret explores
  far less in rotation, so the search of a target in early training is slower.
- Undecided: whether the gun settles (the problem under test). The CSV holds no gun-motion or
  fine-error column; decision only at save 36 through the E5 true-geometry probe. Nothing read
  at 280 k bears on it.
- Within noise: kill/ep above 570 at 200–280 k (side smaller: 291–318 vs 354–360 ⟹ confounded by
  side).

## Options and markers

- Early probe at save 10 (true-geometry throw-away build, side 500, 8 episodes) for a first read
  of gun yaw motion and within-1° share vs 570 at a comparable stage (570 save 4–6 on the same
  instrument would be needed: 570's E5 references are at save 36). Launch ⟹ G7.
- Marker save 19 (≈ 515 k): bin 2 open? hit vs 570 at equal side; early stop only on collapse.
- Marker save 36: E5 decision.

## Update at 605 k (save_19 written 12:23; read 2026-12-09 14:27)

| index | hit 570 / 571 | kill/ep 570 / 571 | side 570 / 571 | Hc 570 / 571 | skip 570 / 571 | ep (s) 570 / 571 |
|---|---|---|---|---|---|---|
| 280–320 k | 0.352 / 0.345 | 15.3 / **17.1** | 364 / 327 | −0.41 / −0.29 | 0.042 / 0.043 | 34 / 34 |
| 360–400 k | 0.339 / **0.371** | 14.2 / **19.8** | 416 / 310 | −0.45 / −0.65 | 0.056 / 0.141 | 43 / 33 |
| 440–480 k | 0.358 / 0.366 | 15.6 / **19.3** | 413 / 367 | −0.33 / −0.73 | 0.047 / 0.255 | 57 / 42 |
| 520–560 k | 0.383 / 0.387 | 17.9 / **20.9** | 412 / 340 | −0.51 / −0.74 | 0.029 / 0.200 | 88 / 54 |
| 600–605 k | 0.304 / 0.310 | 11.2 / **15.2** | 481 / 391 | −0.44 / −0.55 | 0.027 / 0.120 | 74 / 55 |

- Curriculum: bin 2 at 583 k vs 352 k (570) ⟹ delay grows 97 k → 231 k (seed spread 84 k).
  bin 3 not open (570: 617 k).
- At equal side 350–450 (rows ≤ 605 k): hit 0.36 vs 0.34–0.35, kill/ep 18.7–18.9 vs 14.2–14.7
  (one seed, rows at different indices). Train hit not behind once the side is matched.
- Break at ≈ 345 k (cross_windows): Hc −0.31 → −0.71 and skip 0.05 → 0.24 by 420 k, kl
  0.030 → 0.040, Hd 0.44 → 0.39; hit 0.354 → 0.382 and kill 18 → 21 rise slightly, every α on its
  floor ($10^{-4}$) since 146 k. skip peaks 0.24–0.26 at 400–480 k (570 ≤ 0.07), back to 0.12 at
  600 k. A quarter of the minibatches skipped by `target_kl` slows the updates: candidate
  contributor to the widening curriculum delay. Which continuous dimension narrows is not
  readable (Hc is a mean): probe σ per head.
- Early-stop condition (curriculum or hit collapsing against 570 at equal index): **not met** —
  no collapse, a growing delay.
- The tested effect (gun settling) is still unreadable in the CSV.

## Update at 884 k (save_32; read 2026-12-09 20:47)

- Curriculum: bin 3 still closed (570: 617 k) ⟹ delay ≥ 267 k; bin 2 sampled 0.3–0.8 since 600 k.
- At equal side (rows 500–884 k): hit 0.35–0.36 vs 0.34–0.35, kill/ep 17.5–18.3 vs 14.1–14.8,
  **miss 26–28 m vs 21–22 m** (every side band). miss rises 25 → 32 m from 600 k (570 flat
  19–24 m) — miss is the miss distance of landed shells: consistent with the off-axis trigger ×2
  of the s19 probe (far shots off target), not with a worse placement of aimed shots.
- Second KL wave from ≈ 780 k: skip 0.03 → 0.17, kl 0.042, Hc −0.52 → −0.89, Hd 0.29 → 0.23;
  `alpha_canon_y` and `alpha_dir_y` off their floor from ≈ 800 k (1.7e-4; 570: canon_y off floor
  from 680 k).
- r, r_hit, r_rcv: peak at 400 k then fall to 600 k and stay — long-window per-decision means,
  diluted by longer episodes and larger sides (ep 33 → 66–112 s); not read as a regression.

## Update at 1297 k (save_48 written 2026-12-10 06:44; read 06:45, running)

Throughput since save_32: 27 k per ≈ 39 min (save_32 20:17 → save_48 06:44). `config.json` still
missing from the run folder (the script's « launched » date and config diff are void for this
read).

- Curriculum: bin 3 opened at 884.6 k (570: 616.7 k ⟹ delay 268 k, was 231 k at bin 2: no longer
  widening). Bin 4 closed at 1297 k (570: 1371 k). Frontier state « bin 3 open, bin 4 closed »:
  571 from 885 k, 570 617–1371 k.
- Train plateau 884 → 1297 k: hit 0.31–0.36, kill/ep 15–18, miss 30–34 m, no trend over 410 k
  (40 k windows, sd of a 15 k window: hit 0.01, kill 0.8).

Equal frontier state, by side band (571 rows 895–1297 k, 570 rows 617–1371 k):

| side (m) | hit 570 / 571 | kill/ep 570 / 571 | miss (m) 570 / 571 | ep (s) 570 / 571 | dry 570 / 571 | s (s) 570 / 571 | skip 570 / 571 | Hd 570 / 571 |
|---|---|---|---|---|---|---|---|---|
| 250–350 | **0.363** / 0.337 | 15.9 / **16.6** | **25.1** / 30.8 | 114 / 90 | **0.62** / 0.72 | 12.5 / 8.6 | 0.039 / 0.074 | 0.37 / 0.31 |
| 350–450 | **0.354** / 0.335 | 15.3 / **16.5** | **25.1** / 31.1 | 102 / 88 | **0.68** / 0.76 | 12.4 / 9.2 | 0.041 / 0.081 | 0.37 / 0.30 |
| 450–600 | **0.365** / 0.333 | 16.0 / **16.3** | **25.0** / 31.5 | 116 / 95 | **0.73** / 0.78 | 14.8 / 10.1 | 0.049 / 0.072 | 0.36 / 0.29 |
| 600–800 | **0.356** / 0.338 | 15.2 / **16.7** | **26.7** / 31.5 | 120 / 89 | **0.75** / 0.80 | 17.5 / 10.3 | 0.038 / 0.079 | 0.37 / 0.30 |

- Same sign in the four bands: hit −0.02 / −0.03 (the 500–884 k lead 0.35–0.36 vs 0.34–0.35 is
  gone), kill/ep +0.3 / +1.5, miss +5–6 m, episodes 20–30 s shorter, dry share +0.05 / +0.10, dead
  tanks' lifetime 3–7 s shorter. One seed; the `side` column is one episode against 16-episode
  windows for hit / kill ⟹ band matching is coarse.
- Consistent with the s32 probe and match (trigger more open off-axis, reserve emptied sooner):
  more shells spent per episode, as many kills, lower hit ratio, farther misses. Train rules only.
- Break at 1170–1200 k: Hd 0.257 → 0.41 in 45 k (window sd 0.01–0.02), alone — skip falls
  0.061 → 0.042, kl / clip / Hc / hit / kill flat. The teacher returns to bin 0 30 k later
  (p_bin_0 0.13 → 0.57 at 1200 k, bin 2 at its floor 0.06). Hd ≈ H(zoom) outside armed states:
  which of zoom or trigger reopened is not readable in the CSV (probe).
- Hc −0.69 (1140 k) → −1.05 (1297 k), lowest of the run; `alpha_canon_y` off its floor again from
  1245 k (1.5e-4), `alpha_canon_x` off its floor for the first time (1.2e-4 at 1297 k). 570 at
  the same index: `alpha_canon_y` 4–6e-4, `alpha_canon_x` 2–3e-4, `alpha_dir_y` up to 1.8e-3 ⟹
  under the cubic response the aim and throttle σ stay nearer their entropy target ≈ 300 k longer.
- skip third wave 0.11 at 1040–1080 k, 0.04–0.07 since.
- r / r_hit / r_rcv: flat 0.003–0.005 since 1000 k (long window, diluted by 90–125 s episodes).

### Diagnosis at 1297 k

- Established (CSV, train rules): no collapse, no progress either — a 410 k plateau below 570's
  hit and above its miss at equal side and frontier state, with at least as many kills per
  episode in shorter, drier episodes.
- Undecided: saves 33–48 are unjudged — last game match and true-geometry probe are save_32;
  the E5 decision probe at save 36 (plan protocol) has not been run. Whether the Hd rise at
  1170–1200 k is the trigger or the zoom.
- Not attributable: the bin-4 timing (570 opened it at 1371 k, 571 has 74 k left to tie).

### Options and markers

- Game match save_48 vs 571 save_32 / 570 save_36, sides 1000 / 500, 8 matches each (≈ 22 min,
  GPU shared): prediction if the plateau hides a trigger change — dry at 10 s and « canon bas »
  move beyond sds; if not — ≡ save_32. Launch ⟹ G7.
- E5 true-geometry probe at save 36 (side 500, 8 episodes, ≈ 3 min, throw-away build
  `b38d906d`): formal decision of the plan; save_32 already met the placement bound. Launch ⟹ G7.
- Marker: bin 4 opening against 1371 k; `alpha_canon_x` leaving its floor (turret-yaw σ under
  target, 570's precursor of the swing growth).

Game match at save_48 (2026-12-10 07:09): see [matches/save_48.md](matches/save_48.md) — the plateau hides a change of gun hold (« canon bas » gone since save_32) and a slightly later dry-out, combat equal.
