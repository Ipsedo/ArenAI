# Idea round: turning the turret to a target behind

2026-12-30, on `outputs/idle_duel_014_ppo_liquid` (raw state) and `015` (scaled), one seed each, 100 k index. Piece redesigned:
how the agent tries, and is paid for, turning its turret to a target over 90° off. Nothing trained, nothing launched.

## Verdict

**Incomplete round: one scout of five reported, five designs, none stands. The reading made on the way moves the problem: the
turret stops following the target's side at 50–60° off, about where the target leaves the camera, not at 90°.**

Four viewpoints are not covered, which is not « nothing found »: control engineer, animal trainer, game-bot programmer, drill
instructor. A safety filter of the model stopped them; the two errors that name a reason say `reasoning_extraction`. Second tour not
run for the same reason.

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
- Lead, not established: the command follows the side in the camera image and not in the panorama.

## Designs

| design | flaw or break | removal test on the exports |
|---|---|---|
| a perturbed reading of the memory, held 3 s | the probability of a held draw is not the one PPO needs (corrections published); at today's spread the held push is under 0.3, which earned −0.003 ± 0.014 | not run |
| targets that withdraw after a time | hits are paid one by one, the first ones most: arriving late still collects | failed on 015 |
| each duel also learned as its mirror image | the light is fixed to the camera, on one side: a mirrored image does not exist in the game | failed at the limit |
| births opened outward from the gun axis | its gate, kills on the worse side, passes by the long way (0.58–0.72 killed on the other side over 80°) | its own refuting outcome is met: a cliff, not a gradual fall |
| progress toward bearing in the common pay | the arena's reward holds this potential; the critic cancels it as it learns it | not run (refusal) |

Targets that withdraw: gain of the imposed whole turn on the pay collected before the withdrawal.

| withdrawal after | 20 decisions | 30 | the design's own (46 / 54) | none within 100 |
|---|---|---|---|---|
| 014 | +0.22 ± 0.07 | +0.52 ± 0.12 | +0.65 ± 0.14 | +0.52 ± 0.13 |
| 015 | +0.11 ± 0.05 | +0.08 ± 0.11 | −0.06 ± 0.15 | +0.04 ± 0.15 |

Arms shuffled: −0.04 to +0.01.

Mirror, limit value: the part of the command common to both sides removed from the saved agents, first 10 decisions, 384 duels each,
over 90° off. Right side 0.51 / 0.55, AUC 0.49 ± 0.03 / 0.60 ± 0.03; shuffled 0.53 / 0.51, side imposed 1.00. At 50 k the common
part was small (+0.04 / +0.13) and the side was not followed either (−0.15 / −0.08).

## Found on the way

- The duel pays hits, not the kill: in the last tenth of training a killed target costs 14.6 / 14.3 shells and 11.5 / 11.2 hits.
- The light (200, 300, 200) is written as is where the shader expects a position seen from the camera: every camera image and
  panorama view is lit from its own side (`renderer.cpp:132`, `diffuse_fs.glsl:36`, `thread_pool.cpp:125,169`). Its effect is not
  measured.

## Limits

- One seed per run; the exports hold agents already trained. What a design would do from scratch is not covered, the mirror first.
- Precedents were read by the scout through a page extractor, one of them as a search summary only.

## Candidates

| viewpoint | mechanism | stopped at | picked | run | game |
|---|---|---|---|---|---|
| roboticist, simulation to real | perturbed reading of the memory held 3 s | flaw: probability of the held draw; breaks at today's spread |  |  |  |
| roboticist, simulation to real | target that withdraws after a time | removal test, 015 |  |  |  |
| roboticist, simulation to real | mirror image learned with each duel | flaw: light fixed to the camera; removal test at the limit |  |  |  |
| roboticist, simulation to real | births opened outward from the gun axis | removal test: cliff at 50–60° |  |  |  |
| roboticist, simulation to real | progress toward bearing in the common pay | refusal 2026-11-24, at its edge: « separate aim credit on a potential Φ » |  |  |  |

`ev=6178cac7 on=observation,network,loss,reward` — disposable scripts, not in the repo.
