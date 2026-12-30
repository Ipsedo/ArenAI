# Idle duel with images: the panorama turns the turret by the scenery, not by the tank

2026-12-30, `idle_duel_014` (raw state vector) and `015` (scaled), save_0 to save_10 (100 k index), same initial weights. No training of
the agent, no play. The 2048 duel starts of `2026-12-30_idle-duel-target-side.md`, then 512 starts redrawn on moved sites (launched
with the developer's yes, rule written before). Readings and rule: `outputs/idle_duel_scenery_2026-12-30/`. The dig that reached the
same cause apart: `2026-12-30_ideas-mirror-behind.md`.

## Verdict

**The mirror is real, and the scenery makes it. Every duel is born on the same 60 m square of the one map, where the sky is open toward the
target and just as open half a turn away. The panorama turns the gun to an open end: the target's when it is ahead, the other one when it is
behind. With the tank wiped out the push is the same; on births moved over the map it is gone (+0.31 → +0.04). By the rule: the single site
makes the false cue; next, the training gate for the duel with its site drawn.**

The lesson learned ahead is enough to make the mirror, before anything is paid behind. That the pay behind adds nothing was not measured.

## Tank or scenery

Push of the panorama toward the target, command before tanh, ± 0.01, 500 duels born over 90° off (camera without target). Tank wiped: its
32° window blurred, and the window at the opposite bearing too. Tank alone: that window pasted in another duel's panorama turned at random.

| | 014 s5, 45° | 015 s5, 45° | 014 s10, 45° | 015 s10, 45° | 014 s5, 135° | 015 s5, 135° | 014 s10, 135° | 015 s10, 135° |
|---|---|---|---|---|---|---|---|---|
| whole | +0.42 | +0.33 | +0.31 | +0.28 | −0.28 | −0.19 | −0.05 | −0.05 |
| tank wiped | +0.40 | +0.32 | +0.26 | +0.22 | −0.29 | −0.20 | −0.09 | −0.08 |
| tank alone | +0.06 | +0.04 | +0.04 | +0.05 | −0.06 | −0.05 | 0.00 | 0.00 |

| AUC of the side, target 110–180° off, save_10, 014 / 015 | encoder | memory |
|---|---|---|
| whole | 0.92 / 0.93 | 0.91 / 0.89 |
| tank wiped | 0.89 / 0.89 | 0.88 / 0.87 |
| tank alone | 0.61 / 0.61 | 0.60 / 0.59 |
| same-shape network taught on the tank alone, unseen duels | 0.94 | |

Hence « the memory holds the side of the target beyond 110° and the command does not read it » (camera and panorama note) falls: the memory
holds the side of the scenery. The tank is lost from the panorama encoder on.

## The false cue

| share of sky by bearing from the target | 0° | 45° | 90° | 135° | 180° | twice-per-turn contrast |
|---|---|---|---|---|---|---|
| the square of the runs, 2048 starts | 49 | 36 | 32 | 41 | 50 | +8.3 ± 0.2 |
| square moved, 512 starts | 47 | 47 | 47 | 47 | 48 | +0.2 ± 0.3 |

- The command follows each duel's own sky where it departs from the target: correlation 0.69 / 0.63 at save_5, 0.56 / 0.59 at save_10; another
  duel's sky 0.05.
- Not confirmed: the wrong push does not grow with the sky open opposite the target (−0.28 / −0.34 / −0.22 by third, 014 save_5). « Open sky » is
  a stand-in for what the network reads in the relief.
- Sites: one height map (`arenai_core/src/environment.cpp:33`), square centred on 0 (`spawn_placement.cpp:14`), side 60.

## Lesson ahead, before any training

Change of the push behind (over 110°) per unit of push gained ahead (18–100°), first-order step from untrained weights.

| | draws of weights | median or mean | wrong way behind |
|---|---|---|---|
| duel starts as born | 20 | −0.51 ± 0.05 | 20 of 20 |
| tank wiped | 10 | −0.42 | 10 of 10 |
| tank alone | 10 | +0.18 | 3 of 10 |

Neither seed 1 nor the untrained geometry makes the mirror. A true step gives the predicted change within 0.001.

## Moved sites

| rule, in this order | read | |
|---|---|---|
| command and own sky correlate under 0.25: undecided | 0.39 to 0.57 | no |
| push ≤ +0.10 and contrast ≤ 4: the single site | +0.04 and +0.2 | **yes** |
| push ≥ +0.20 and contrast ≥ 4: the clear line of fire asked at birth | | no |

Push = mean of 45° and 68°, saves 5 and 10 of both runs. Square drawn over ± 700 m, everything else equal, clear line of fire included.

## Consequences

- **Births that open outward from the gun axis**: on this square they teach the false cue first, and the turn behind comes out worse. On drawn
  sites that reason is gone: a target in random scenery, taught ahead only, leaves +0.02 / +0.03 behind (dig note). Whether the design then helps is open.
- « The panorama turns the turret to the right side up to 100° » is this square's relief. Beyond it, 014 and 015 have no turn to the target outside the camera.
- `011`–`013` got the angle as numbers: untouched.

## Controls

- Zero offset through the same preload: contrast +8.1 ± 1.3, 64 starts, for +8.3.
- Window without a tank pasted: 0.01 at most. Sides shuffled: 0.45–0.57 on the moved sites, 0.47–0.52 on the square.
- First window (± 7°) left an edge of the tank; all figures here are the wider one, same reading.

## Limits

- First frames only, shown 10 times to the memory; one seed.
- What the camera reads, tank or relief, was not measured. Its images are saved for the moved sites only.
- What training on drawn sites gives is not known: it removes the false cue, it does not show that the tank gets read.

`ev=6178cac7 on=observation,network,loss,reward` — disposable scripts, not in the repo.
