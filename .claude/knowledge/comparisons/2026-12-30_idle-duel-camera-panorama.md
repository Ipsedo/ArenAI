# Idle duel with images: what the camera and the panorama each tell the turret

2026-12-30, `idle_duel_014` (raw state vector) and `015` (scaled), save_5 to save_10, no training, no launch. The 2048 duel starts of
`2026-12-30_idle-duel-target-side.md` through the actor run by hand from its saved weights, 10 passes per frame; the bench duels of the
day as a check in play. Readings: `outputs/idle_duel_camera_panorama_2026-12-30/`.

**Corrected the same day** by `2026-12-30_idle-duel-scenery.md`: what pushes the turret and what the memory holds beyond 110° is the relief of the single
birth site, not the target. The figures below stand, their cause does not.

## Verdict

**The lead is refuted: with the target out of the camera, the panorama alone turns the turret to the right side, as strongly at 68° as
at 45°, and up to about 100°. What fails at 50–100° is a turn always made the same way, as strong as that push or stronger, and larger when the
target is not in the camera. Beyond 110° the push itself is gone: the memory holds the side (AUC 0.90 / 0.89) and the turret command
does not read it (0.48 / 0.47). By the rule written before that reading: next, the learning signal of the turn.**

## Push of each view toward the target

Turret command before tanh, half the gap between targets on either side, positive toward the target, save_10. Each view is drawn from
its own duel of the band, so its share is separated from the other's. « One-way » is the part common to both sides.

| target off the gun by | 18–30° | 40–50° | 50–60° | 60–80° | 80–100° | 100–120° | 120–150° | 150–180° |
|---|---|---|---|---|---|---|---|---|
| 014 camera | +0.45 | +0.26 | +0.16 | +0.04 | +0.01 | +0.01 | 0.00 | 0.00 |
| 014 panorama | +0.15 | +0.35 | +0.33 | +0.33 | +0.29 | +0.13 | −0.02 | −0.05 |
| 014 one-way | −0.24 | −0.24 | −0.42 | −0.45 | −0.39 | −0.56 | −0.57 | −0.61 |
| 015 camera | +0.31 | +0.27 | +0.19 | +0.09 | +0.04 | +0.03 | +0.04 | +0.02 |
| 015 panorama | +0.10 | +0.28 | +0.27 | +0.23 | +0.16 | +0.01 | −0.03 | −0.03 |
| 015 one-way | +0.18 | +0.27 | +0.29 | +0.45 | +0.48 | +0.39 | +0.43 | +0.41 |

- Standard errors 0.02 to 0.05. The state vector's share is 0.01 at most. save_8 and save_9 give the same picture.
- Same duel, its own panorama turned, camera and state kept (target over 90° off): 014 +0.34 at 45°, +0.34 at 68°, +0.24 at 90°, +0.10 at
  112°, −0.04 at 135°; 015 +0.29, +0.23, +0.12, +0.01, −0.04 (± 0.02).
- One-way turn, same panoramas (target 60–100° off), camera with the target against camera without: 0.24 → 0.45 (014), 0.26 → 0.41
  (015), +0.21 ± 0.04 and +0.15 ± 0.04.
- In play, first 3 decisions, save_8 to save_10, 60–80° off, 53 duels per run: push +0.27 ± 0.08 / +0.24 ± 0.05, one-way −0.53 / +0.57.
  Hence 0.38 / 0.20 toward the target on the unusual side.

## Where it is lost beyond 110°

The panorama of each duel is turned to put its target at a bearing drawn at random: camera, state and scene no longer betray the side.
AUC of the side, save_10, 3836 views of 959 duels, readers by duel.

| | 014, 30–75° | 014, 110–180° | 015, 30–75° | 015, 110–180° |
|---|---|---|---|---|
| panorama encoder | 0.95 | 0.92 | 0.95 | 0.92 |
| memory output | 0.94 | 0.90 | 0.93 | 0.89 |
| memory output, one reader for all angles | 0.80 | 0.79 | 0.86 | 0.78 |
| turret command | 0.81 | 0.48 | 0.81 | 0.47 |

| rule, in this order | side lost | |
|---|---|---|
| encoder under 0.65 | in the panorama encoder | no |
| memory 0.10 or more under the encoder | in the memory cell | no |
| memory 0.65 or more, command 0.60 or less | at the turret command: learning signal of the turn | **yes, both runs** |

Beyond 110° the command went the wrong way at save_5 and comes back to nothing: push −0.19, −0.08, −0.06, −0.02 (014) and −0.13, −0.06, −0.03, −0.02
(015) at save_5, 8, 9, 10.

## Lead

**A target behind on the left is held in memory as the opposite of a target ahead on the left.** Cosine between what the side changes in the
memory at 135° and at 45°: −0.11 at save_0, −0.94 / −0.91 at save_5, −0.67 / −0.54 at save_10. A turret that learns to turn right ahead then turns wrong
behind. The angle given as numbers has the same sign ahead and behind on one side, which fits `011`–`013` turning right from the first save.
Not established: whether the lesson learned ahead makes this mirror, or the pay received behind.

## Controls

- Hand-run actor against the exported commands: gap 0.008 at most, from the memory's random start; panorama encoder 5e-6.
- Sides shuffled: 0.03 at most on the pushes, 0.48–0.52 on the readers. Camera and panorama shares add up to the whole gap within 0.07.
- Turned panorama: the target's column falls on the asked one (513 for 512).
- The same turn applied to another duel's panorama: 0.58 / 0.58 at the encoder, 0.58 / 0.59 at the memory, against 0.92 and 0.90 / 0.88. A small
  leak is left, far under the reading.

## Limits

- `014` and `015` start from the same initial weights (seed 1): their agreement is not that of two seeds.
- « Readable » is weak: the untrained network gives 0.85 at the encoder and 0.79 at the memory beyond 110°.
- A frame shown 10 times to the memory is not a played duel; the played check covers 60–80° only with enough duels.

`ev=6178cac7 on=observation,network,loss,reward` — disposable scripts, not in the repo.
