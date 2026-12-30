# Idea round: turning the turret to a target behind

2026-12-30, on `outputs/idle_duel_014_ppo_liquid` (raw state) and `015` (scaled), one seed each, 100 k index. Piece redesigned:
how the agent tries, and is paid for, turning its turret to a target over 90° off. Nothing trained, nothing launched.

## Verdict

**Five scouts, 22 designs, 6 mechanisms, 2 standing: exploration noise held over a turn, births opened outward from the gun axis.
Neither has passed a removal test: the exports cannot decide them.**

## Where the side is lost

Share of duels whose turret command, over the first 3 decisions, goes toward the target. save_8 to save_10 together, deterministic,
bench of the day. « Usual side »: the target is on the side the run mostly turns to.

| target off the gun by | 40–50° | 50–60° | 60–80° | 80–100° | 100–120° | 120–150° | 150–180° |
|---|---|---|---|---|---|---|---|
| 014, usual side | 0.96 | 0.90 | 0.97 | 0.88 | 0.85 | 0.71 | 0.86 |
| 014, other side | 0.94 | 0.50 | 0.38 | 0.25 | 0.32 | 0.22 | 0.12 |
| 015, usual side | 0.94 | 1.00 | 1.00 | 0.89 | 1.00 | 0.82 | 0.90 |
| 015, other side | 0.86 | 0.60 | 0.20 | 0.32 | 0.23 | 0.09 | 0.23 |

- 9 to 50 duels per cell. Control: `011`–`013`, the angle given as numbers, same reading: 0.94–1.00 in every cell.
- The 0.89 / 0.88 at 39.5–90° of `2026-12-30_idle-duel-target-side.md` averages both sides and the whole duel.
- The camera's half-width is 39.6°, seen from 20 m behind the gun: a target at 30–45 m leaves it at about 55–65° (derived).
- Not a panorama left unread: alone it pushes the turret to the right side up to about 100°, and a turn always made the same way covers it
  (`2026-12-30_idle-duel-camera-panorama.md`, same day).

## Mechanisms

| mechanism | designs | what the check found | archive | removal test on the exports |
|---|---|---|---|---|
| **noise held over a turn**, scored with its exact density | 5 | sound in one form only: the density of each draw given the previous one, stored at the first row of each chunk, entropy kept on the marginal. The 4 others score a held draw as an independent one. At the learned spread (0.30 / 0.20) a swing over 10 decisions is 43° / 28°, against 16° / 10° independent | `533`–`537` held the same noise but scored it as independent (`81b4d6c0`); arena, no panorama: weakened | not run: needs early saves played |
| **births opened outward**, gate on the direction of the first turn | 4 | sound. A gate on kills or on time passes by the long way; on direction it does not, but the 80–100 k agents fail it at 30–50° (0.77–0.94 for a bar of 0.9). Its premise, that far births teach the one-way turn, is not measured; if the turn learned ahead is what turns wrong behind (lead of the camera and panorama note), it makes things worse | never trained | not run: needs a training |
| camera edges blackened in training, per duel | 1 | sound; mask computed from the current zoom. Births out of the camera and under 60°: 1.8 % → 13 %. Turning the wrong way still keeps 0.78 of the pay there | never tried; `588` kept its zoom on (22.5° half-width) and turned at chance out of view, arena | **failed**: its scout gave it up if the panorama already turns the gun at short range; it does, +0.35 / +0.28 at 40–50° (camera and panorama note) |
| a target or a duel that does not wait | 5 | sound; adds a stake, not a try | never tried | **failed on 015**, below |
| each duel also learned as its mirror image | 3 | the light is fixed to the camera, a mirrored image does not exist in the game; the KL stop freezes the actor once the common part passes about 0.05 | never tried | **failed at the limit**, below |
| progress toward bearing in the common pay | 4 | the critic cancels it as it learns it; the arena's reward holds this potential, the duel's does not | `588`: turn at chance | not run: edge of the refusal 2026-11-24 |

Imposed whole turn against the agent as saved, discounted reward, 768 duels per run born over 90° off.

| | no clock | target withdrawn at 20 / 30 decisions | at the design's own time | duel ended unless a first hit lands by the agent's median | by the short turn + 2 s |
|---|---|---|---|---|---|
| 014 | +0.52 ± 0.13 | +0.22 ± 0.07 / +0.52 ± 0.12 | +0.65 ± 0.14 | +0.65 ± 0.16 | +0.75 ± 0.16 |
| 015 | +0.04 ± 0.15 | +0.11 ± 0.05 / +0.08 ± 0.11 | −0.06 ± 0.15 | +0.05 ± 0.15 | +0.00 ± 0.15 |

Arms shuffled: −0.04 to +0.03.

Mirror, limit value: the part of the command common to both sides removed from the saved agents, first 10 decisions, 384 duels each,
over 90° off. Right side 0.51 / 0.55, AUC 0.49 ± 0.03 / 0.60 ± 0.03; shuffled 0.53 / 0.51, side imposed 1.00. At 50 k the common
part was small (+0.04 / +0.13) and the side was not followed either (−0.15 / −0.08).

Doubts: a held draw of one spread is about the shift of 0.3 that earned −0.003 ± 0.014 on trained agents (not measured on an untrained
one); the births change what is faced, not how a turn is tried.

## Found on the way

- The duel pays hits, not the kill: in the last tenth of training a killed target costs 14.6 / 14.3 shells and 11.5 / 11.2 hits.
- The light (200, 300, 200) is written as is where the shader expects a position seen from the camera: every camera image and
  panorama view is lit from its own side (`renderer.cpp:132`, `diffuse_fs.glsl:36`, `thread_pool.cpp:125,169`). Its effect is not
  measured.

## Limits

- One seed per run; the exports hold agents already trained. What a design would do from scratch is not covered, the mirror first.
- Precedents were read by the scouts through a page extractor, some as search summaries only.
- The four scouts other than the roboticist had the reading above in their brief; the roboticist did not.

## Precedents of the standing

| design | precedent | what differs |
|---|---|---|
| noise held over a turn | autoregressive policies (Korenkevych 2019, arXiv 1903.11524): physical arm, sparse reward, PPO, 50 % of runs learned against none; too strong a hold hurts at low decision rates | images, memory, a choice of side |
| births opened outward | reverse curriculum (Florensa 2017, arXiv 1707.05300): TRPO, starts grown from the goal, uniform starts failed | images, a choice of side |

## Candidates

| viewpoint | mechanism | stopped at | picked | run | game |
|---|---|---|---|---|---|
| roboticist, simulation to real | perturbed reading of the memory held 3 s | flaw: probability of the held draw |  |  |  |
| roboticist, simulation to real | target that withdraws after a time | removal test, 015 |  |  |  |
| roboticist, simulation to real | mirror image learned with each duel | flaw: light fixed to the camera; removal test at the limit |  |  |  |
| roboticist, simulation to real | births opened outward, gate on kills | the gate passes by the long way |  |  |  |
| roboticist, simulation to real | progress toward bearing in the common pay | refusal 2026-11-24, at its edge: « separate aim credit on a potential Φ » |  |  |  |
| animal trainer | births opened outward, gate on the first turn's direction | standing |  |  |  |
| animal trainer | duel lost past the median time to first hit | removal test, 015 |  |  |  |
| animal trainer | noise held 1 s, exact density | standing |  |  |  |
| animal trainer | progress toward bearing in the common pay | refusal 2026-11-24, at its edge: « separate aim credit on a potential Φ » |  |  |  |
| animal trainer | mirror image learned with each duel | flaw: light fixed to the camera; removal test at the limit |  |  |  |
| game-bot programmer | noise held 1 s, scored as independent | flaw: probability of the held draw |  |  |  |
| game-bot programmer | births opened outward, gate on times to first hit | the gate passes by the long way |  |  |  |
| game-bot programmer | duel lost past a time half of the duels beat | removal test, 015 |  |  |  |
| game-bot programmer | progress toward bearing in the common pay | refusal 2026-11-24, at its edge: « separate aim credit on a potential Φ » |  |  |  |
| game-bot programmer | mirror image learned with each duel | flaw: light fixed to the camera; removal test at the limit |  |  |  |
| drill instructor | births opened outward, gate on the first hit by the short way | standing |  |  |  |
| drill instructor | duel lost past the time of the near duels plus a half turn | the clock never binds: over 10 % of the near duels miss entirely |  |  |  |
| drill instructor | perturbed reading of the memory held 1.2 s | flaw: probability of the held draw |  |  |  |
| control engineer | camera edges blackened in training | removal test: the panorama already turns the gun at short range |  |  |  |
| control engineer | perturbed reading of the memory held 1 s | flaw: probability of the held draw |  |  |  |
| control engineer | target that jumps after an exposure | removal test, 015 |  |  |  |
| control engineer | progress toward bearing in the common pay | refusal 2026-11-24, at its edge: « separate aim credit on a potential Φ » |  |  |  |

`ev=6178cac7 on=observation,network,loss,reward` — disposable scripts, not in the repo.
