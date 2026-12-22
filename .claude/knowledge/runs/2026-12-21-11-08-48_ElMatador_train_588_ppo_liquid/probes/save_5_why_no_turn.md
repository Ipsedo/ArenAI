# train_588 save_5 — why the turret does not turn to an enemy outside its camera

Run 588 (`d7bac787`), read 2026-12-22 20:25–20:50, probe binary of 18:37 (`8676122c`, compatibility as
`save_5_reach_start_offset.md`), 32 tanks, 10 shells, sampled. Off view = gun 30° or more off the nearest living
enemy. Advantage = GAE (γ 0.998, λ 0.95) from the save's critic and return scale; push = covariance between the
advantage and the standardised turret noise counted toward the nearest enemy. ± = sd over a bootstrap of episodes.
The critic is off its training spawn on the game-spawn exports. Same account as 571 / 573 / 574 (signal against
noise), re-measured under this reward and spawn.

| export | spawn | side | episodes |
|---|---|---|---|
| `save_5_side550_built_64ep_feat`, `save_5_side1000_built_32ep` | game's | 550, 1000 | 64, 32 |
| `save_5_side{550,1000}_laid_drawn_16ep` | training's | 550, 1000 | 16 |
| `save_5_side550_built_64ep_sde20` (`--sde_every 20`) | game's | 550 | 64 |
| `save_{3,11,20}_side550_built_{32,16,16}ep` | game's | 550 | 32, 16, 16 |

## Every link passes, the product is small

`rl-hypothesis/scripts/turret_push_parts.py`, game's spawn, side 550, push × 1000 in return units:

| yaw off the nearest | total | from the potential | from hits, kills, received | from the critic | total / sd(A) |
|---|---|---|---|---|---|
| 5–30° | +11.4 ± 3.8 | +2.6 ± 0.5 | +4.6 ± 3.0 | +4.3 ± 1.7 | +0.036 |
| 30–90° | +4.7 ± 1.2 | +3.6 ± 0.3 | −0.3 ± 1.2 | +1.4 ± 0.8 | +0.015 |
| 90–180° | +2.8 ± 1.1 | +3.7 ± 0.4 | −1.2 ± 1.1 | +0.3 ± 0.7 | +0.009 |

- Noise → closing on the nearest over 2 decisions: correlation 0.25–0.31. Closing → potential, same target: slope
  0.58–0.74 of the 1/180 per degree expected. One-step limit of the potential's push: +5.5 to +6.8.
- The potential's push is what its scale gives: a noise step of 2° is 0.006 return units against sd(A) 0.32.
- Off view the hits add nothing; in view they add as much as the potential.

Training's spawn (16 episodes): 30–90° +1.8 ± 1.8 (side 550), +5.1 ± 1.5 (side 1000); 90–180° −6.5 ± 2.7,
−0.2 ± 1.8.

## Refuted on this run

- More training: mean command toward an off-view enemy under 100 m, AUC 0.496 ± 0.006 (save_3, 81 k), 0.506 ± 0.005
  (save_5), 0.495 ± 0.009 (save_11, 297 k), 0.496 ± 0.006 (save_20, 540 k); a gun starting 30–60° off stays at
  43–48° after 1.5 s at the four saves.
- Exploration cannot produce a turn: over 2 s the applied command's extreme deciles turn the turret +38° / −33°
  (white noise) and +110° / −115° (noise held 2 s).
- The turn is not paid: windows of 2 s starting off view, top against bottom 20 % of noise toward the enemy,
  advantage at the window's first decision +0.125 ± 0.044 sd (white), +0.246 ± 0.046 (held); correlation
  0.053 ± 0.018 and 0.091 ± 0.018 (`held_noise_windows.py`).
- The policy undoes the noise: its mean command answers −0.146 ± 0.022 (white) and −0.096 ± 0.005 (held) per unit
  of noise command.

## Supported, not established

`front_enemy_push.py`. Nobody within 30° of the gun at the first decision: 0.07 / 0.05 of the tanks under
training's spawn (sides 550 / 1000), 0.22 / 0.21 under the game's. Nobody within 30° and still armed: 0.036 / 0.024
of the decisions against 0.066 / 0.075. Push toward the nearest off-view enemy, in sd(A):

| | side 550 | side 1000 |
|---|---|---|
| training's spawn | −0.0066 ± 0.0055 | +0.0076 ± 0.0043 |
| game's spawn | +0.0113 ± 0.0026 | +0.0251 ± 0.0041 |

Under training's spawn the push is within noise of zero (pooled +0.0005 ± 0.0035); the gap to the game's spawn is
3 sd at each side, on one export per cell (exports of one policy disagree by ≈ 4 sd, 574's note): not evidence
alone. With 32 tanks another enemy is within 10° of the gun on 0.33–0.40 of the decisions.

## Not measured

The head's gradient step against a clean one (571: 1.4 % off view, 15 % in view); the same readings with 16 tanks.

## 2026-12-22 21:45 — training's spawn on 64 episodes: the push is not zero

Exports `save_5_side{550,1000}_laid_drawn_64ep` (probe binary and settings as above, GPU free). Rule written
before the reading: « the push is zero under training's spawn » holds iff, at both sides, the push toward the
off-view nearest enemy is within 2 sd of zero and more than 3 sd under the game spawn's.

| push toward the nearest off-view enemy, sd(A) | side 550 | side 1000 |
|---|---|---|
| training's spawn, 64 episodes | +0.0054 ± 0.0021 | +0.0070 ± 0.0021 |
| training's spawn, 16 episodes (above) | −0.0066 ± 0.0055 | +0.0076 ± 0.0043 |
| game's spawn | +0.0113 ± 0.0026 | +0.0251 ± 0.0041 |

- Rule not met: the push is 2.6 and 3.3 sd above zero. Refuted: a zero push under training's spawn. It is half
  (side 550, 1.8 sd under the game's) to a quarter (side 1000, 3.9 sd under) of the game spawn's.
- Split, × 1000 return units, 30–90° / 90–180°: side 550 +2.8 ± 1.1 / +1.7 ± 1.4 (potential +0.9 ± 0.3 /
  +0.8 ± 0.4, hits +0.9 ± 1.2 / +0.1 ± 1.1); side 1000 +3.1 ± 0.8 / +1.2 ± 0.9 (potential +2.4 ± 0.3 / +1.8 ± 0.3).
  The −6.5 ± 2.7 read on 16 episodes at 90–180°, side 550, was noise.
- Nobody within 30° of the gun at the first decision: 0.06 / 0.06 of the tanks (game's spawn 0.22 / 0.21): holds.
- Turret noise σ by yaw off the nearest (< 5° / 5–30° / 30–90° / > 90°): side 550 0.024 / 0.104 / 0.031 / 0.029
  (0.068 when nobody is within 30° of the gun), side 1000 0.045 / 0.280 / 0.253 / 0.233; game's spawn, side 550
  0.029 / 0.239 / 0.175 / 0.204. Off-view 2 s windows, turret rotation toward the enemy, 10th / 50th / 90th
  percentile: −14 / 0 / +13° and −28 / 0 / +29° under training's spawn, −23 / 0 / +26° under the game's: turns
  happen, their median is zero.
- Stands: the turn toward an off-view enemy is paid at 0.5–0.7 % of sd(A) per decision under training's spawn,
  and is not learned from 81 k to 540 k. Not measured: the head's gradient step against a clean one.

## 2026-12-22 22:50 — where the aim potential's own signal is lost

`rl-hypothesis/scripts/aim_signal_dilution.py`, 64-episode exports, off-view decisions. Correlation between the
turret noise toward the nearest enemy and the aim potential credited in several ways (± sd over episodes). The
payment at the cut is the last step's $-\Phi_T$ that $\Phi(\text{end}) = 0$ pays; « without » keeps the potential
at the cut ($(\gamma - 1)\Phi_T$ on the last step).

| | training's spawn, 550 | training's spawn, 1000 | game's spawn, 550 |
|---|---|---|---|
| aim error two decisions later minus now | 0.096 ± 0.006 | 0.158 ± 0.008 | 0.216 ± 0.007 |
| potential, λ 0.5, without the payment at the cut | 0.086 ± 0.005 | 0.146 ± 0.008 | 0.196 ± 0.007 |
| potential, λ 0.8, without the payment at the cut | 0.062 ± 0.005 | 0.114 ± 0.006 | 0.144 ± 0.005 |
| potential, λ 0.95, without the payment at the cut | 0.030 ± 0.003 | 0.060 ± 0.004 | 0.073 ± 0.003 |
| potential, λ 0.95, as trained | 0.010 ± 0.003 | 0.023 ± 0.003 | 0.035 ± 0.002 |
| whole advantage, as trained | 0.008 ± 0.002 | 0.010 ± 0.003 | 0.013 ± 0.003 |

- sd of the credited potential 0.096 / 0.086 / 0.104, of which the payment at the cut is half (0.048 / 0.043 /
  0.056 without it); sd of the rest of the advantage (events and critic) 0.301 / 0.205 / 0.296.
- Three losses, in the reward and its credit: the payment at the cut divides the potential's link by 2–3; the
  credit over λ 0.95 divides what is left by about 3 against λ 0.5; the rest of the advantage, three times the
  potential's sd, brings it to 0.008–0.013.
- A replay on a policy that was not retrained under these variants: it bounds the signal, not what a training
  would do with it.
