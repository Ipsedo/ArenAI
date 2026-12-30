# Dug idea: the turn learned ahead comes out wrong behind

2026-12-30, `idle_duel_014` (raw state vector) and `015` (scaled), save_0 to save_10 (100 k index), same initial weights. Nothing
launched: scripts under 1 min on the 2048 recorded duel starts and the saved weights. Idea of the session, not of the developer.

## Verdict

**Rival A stands, rival B falls, but what carries the mirror is the scenery, not the target. Every duel is born on the same 60 m
square, in a valley: the ground is low toward the target and as low half a turn away. The panorama turns the gun toward an open end
of the valley: at save_5 the scenery gives +0.45 / +0.37 of the push at 45° and the target +0.03 / +0.02. Ahead, the nearest open end
is the target's; behind, it is the other one.**

## Report

```
idea        the memory holds a target behind on the left as the opposite of a target ahead on the left, so the turret
            turn learned ahead comes out wrong behind. (A) the lesson ahead makes it by spilling; (B) the pay behind does
breaks      1. wording: the memory holds the open end of the valley, not the target. The target's own share of the push is
               right on both sides, ahead and behind, and small (+0.02 to +0.07)
            2. B: the mirror is there at 10 k (cosine -0.87 / -0.96), when births 110-180 deg off had been paid 0.00
            3. the cosine alone proves nothing: the reading makes the picture at 135 deg the one at 45 deg turned half a turn,
               sign changed; any scenery alike at both ends gives a cosine under 0
            4. « births opened outward would be worse » holds only on this one site, and the harm is undone fast by a perfect lesson
replaces    nothing: a cause, not a remedy. It replaces the lead of the camera and panorama note, and corrects its verdict:
            « the panorama turns the turret to the right side up to 100 deg » is mostly the scenery
archive     never tried. Close: spill of the on-target shots on the trigger (2026-12-28), real but not the cause there;
            « what in the scene betrays the side was not looked for » (target-side note). No refusal met:
            the row 2026-12-19 « range duels » (sites on a 1 km grid) is dropped, not refused
code        site: environment.cpp:33-35 (one height map), spawn_placement.cpp:14-15 (square centred on 0), idle_duel.cpp
            (--spawn_side 60). Sound: A is the ordinary update of shared weights, no flaw of the learner
precedent   Song 2020, Schaul 2019, Suau 2023, below
refuted by  the saved agents placed on other sites of the map, below
```

## Scenery or target

Ground share of the panorama's columns, 1500 duels, by bearing from the target (se 0.005; bearings shuffled: 0.66–0.69 everywhere):

| 0° | ±28° | ±51° | ±84° | ±107° | ±129° | ±152° | 180° |
|---|---|---|---|---|---|---|---|
| 0.49 | 0.65–0.70 | 0.75–0.79 | 0.79 | 0.73–0.75 | 0.64–0.67 | 0.59 | 0.54 |

0.78 of this variation repeats twice per turn.

Exchange: in the same panorama, the 30° window with the target and the one half a turn away change places. Turret command before
tanh, positive toward the end where the target was born, 811 duels born over 90° off, se 0.01.

| end placed at | | 014 s5 | 014 s8 | 014 s10 | 015 s5 | 015 s8 | 015 s10 |
|---|---|---|---|---|---|---|---|
| 45° | scenery | +0.45 | +0.32 | +0.27 | +0.37 | +0.39 | +0.26 |
| | target | +0.03 | +0.04 | +0.07 | +0.02 | +0.06 | +0.06 |
| 135° | scenery | −0.37 | −0.21 | −0.15 | −0.27 | −0.20 | −0.14 |
| | target | +0.04 | +0.04 | +0.07 | +0.02 | +0.06 | +0.05 |

Known answers: two windows without target exchanged, 0.030 at most (014 save_5, as large as its target share; 0.017 at most
elsewhere); a network taught on targets pasted in random scenery, scenery 0.00, target +0.23.

## A: a lesson given ahead only

From the starting weights, « turn toward the target » taught on targets 0–100° off, no lesson at all behind. Panorama encoder, memory
and turret read-out learn (Adam 1e-4, norm clip 0.5, 192 views a step); read on duels never shown, camera without target.

| | push 45° | 90° | 112° | 135° | 158° | cosine 135° / 45° |
|---|---|---|---|---|---|---|
| runs, save_5 (014 / 015) | +0.43 / +0.34 | +0.08 / +0.10 | −0.16 / −0.09 | −0.28 / −0.20 | −0.21 / −0.12 | −0.94 / −0.90 |
| lesson ahead, 100 steps, 4 initial weights | +0.28 to +0.30 | +0.18 to +0.20 | −0.04 to 0.00 | −0.16 to −0.13 | −0.12 to −0.10 | −0.95 to −0.90 |
| same, 200 steps | +0.31 to +0.33 | +0.27 to +0.32 | +0.06 to +0.15 | −0.06 to +0.02 | −0.06 to −0.01 | −0.60 to −0.01 |
| **target pasted in random scenery**, 100 steps, 2 initial weights | +0.38, +0.39 | +0.38 | +0.22, +0.23 | +0.02, +0.03 | −0.02, +0.01 | +0.17, +0.21 |
| target cut out, 100 steps | +0.29 | +0.25 | +0.03 | −0.09 | −0.05 | −0.64 |
| lesson at all angles, 100 steps | +0.22 | +0.22 | +0.22 | +0.22 | +0.16 | +0.95 |
| sides drawn at random, 200 steps | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | −0.11 |

- The mirror comes without any lesson behind, from four sets of initial weights: neither seed 1 nor the untrained geometry makes it.
- It fades as the lesson ahead goes on, without a lesson behind: the fade from save_5 to save_10 is no proof that the pay behind repairs it.
- Scenery untied from the target: no mirror. This is the limit value of a removal.

## B: what was paid behind

Mean pay of a duel by birth angle and tenth of training (`duels.csv`), 014 / 015.

| born off by | 0–10 k | 10–20 k | 30–40 k | 40–50 k | 50–60 k | 90–100 k |
|---|---|---|---|---|---|---|
| 18–60° | 0.58 / 0.46 | 2.12 / 1.73 | 3.46 / 3.00 | 3.75 / 3.49 | 4.07 / 3.46 | 4.53 / 4.12 |
| 110–150° | 0.00 / 0.00 | 0.07 / 0.03 | 0.24 / 0.12 | 0.31 / 0.21 | 0.51 / 0.50 | 3.71 / 3.67 |
| 150–180° | 0.00 / 0.00 | 0.00 / 0.00 | 0.03 / 0.00 | 0.05 / 0.02 | 0.13 / 0.15 | 3.13 / 3.60 |
| `011`, angle as numbers, 150–180° | 0.00 | 0.49 | 2.62 | 3.11 | 3.74 | 5.93 |

The mirror over the same saves, 014 / 015 (camera part borrowed from save_5, the same for both sides; from save_0: same signs):

| | save_1 | save_2 | save_3 | save_4 | save_5 |
|---|---|---|---|---|---|
| push at 45° | +0.17 / +0.11 | +0.34 / +0.24 | +0.44 / +0.33 | +0.45 / +0.35 | +0.48 / +0.39 |
| push at 135° | −0.09 / −0.09 | −0.21 / −0.16 | −0.28 / −0.23 | −0.31 / −0.24 | −0.33 / −0.24 |
| cosine 135° / 45° | −0.87 / −0.96 | −0.92 / −0.96 | −0.94 / −0.93 | −0.93 / −0.93 | −0.94 / −0.93 |

Both grow together, one lesson. Births over 110° off are 0.39 of the duels and 0.29–0.36 of the decisions before 50 k: seen, not paid. The
critic's own estimate can still push there; its sign was not measured.

## Points looked up

- **Panorama**: four flat views of 90° side by side, column 512 = gun heading, left of it = left, seam straight behind
  (`panorama_camera.cpp:40-47`); 0.35° a column; horizontal whatever the gun's elevation. Circular padding in width at each of the
  4 layers of stride 2, no pooling, 4 numbers per 5.6° column (`panorama_encoder.cpp:47-55`): the seam is not treated apart.
  Then flattened, 256 of the 576 inputs of the memory, one weight per column; the turret reads the memory linearly.
- **Light**: fixed to each view, so the same in all four: it repeats every 90° and cannot by itself oppose 45° to 135°.
- **Update**: rollout of 300 decisions × 32 duels, 4 passes, batches of 80 chunks of 30 decisions. The advantage is normalised once
  over the rollout's live decisions (`ppo_objective.cpp`, `normalized`), not per batch nor per angle: the paid duels ahead set the scale.
- **One-way turn**: with a wrong push behind, straight behind is a resting point: from either side the gun goes back to it. A turn always
  made the same way gets out of it, and it grows as the runs begin to be paid behind. It fits a way out of the mirror, not its maker;
  its advantage was not measured.

## Consequence for « births that open outward »

Lesson at 0–100° for 100 steps, then at all angles: behind (135°) −0.16 → +0.10 after 25 steps, +0.22 after 50 (2 initial weights: +0.22, +0.24); from
zero at all angles +0.22 takes 100. Births held under 45° first: the push is still right at 68° (+0.13), wrong from 90° (−0.05), and behind takes 100
steps to come back. In a run the lesson behind is not perfect: it waits for a gun that arrives.

## Refuting measurement

| | |
|---|---|
| loop | the saved agents, save_5 and save_10, on 512 duel starts per run whose square is moved to sites drawn over the terrain; same reading, same exchange |
| if true | ground no longer low at both ends on average; push of the panorama at 45–68° falls from about +0.3 to the target's share, under +0.10 |
| if false | it stays above +0.20 |
| noise | ± 0.02 |
| cost | launch gate: the site is a constant today, a disposable copy of the bench is needed; about 6 min for 512 starts (0.74 s per birth on the recorded ones) |
| then, for a remedy | training gate: the duel with its site drawn, one variable, against 014 / 015. If the scenery is the cause, no wrong push beyond 110° at save_5 |

The tangent kernel read at saved weights is not needed: the lesson above is its integrated form, and it isolates A by construction.
B is settled by what was paid, not by the kernel.

## Precedent

| source | what it shows | what differs |
|---|---|---|
| Song et al. 2020, observational overfitting, arXiv 1912.02975 | PPO agents steer by the scoreboard and the clouds, tied to progress; blacking the scoreboard out raises the test reward by about 10 % | many levels; here one site, and the cue is wrong half of the time |
| Suau et al. 2023, policy confounding, arXiv 2306.02419 | on-policy PPO rests on what its own paths tie to the pay, fails off those paths | grid worlds |
| Schaul et al. 2019, ray interference, arXiv 1904.11455 | a shared part opposes two contexts; with on-policy data the unpaid one stalls, supervised learning does not | bandits; fits births behind left unpaid to 40 k |

Read through a page extractor.

## Limits

- The lesson is an ideal one (the right side, given), not PPO's noisy advantage; the camera is held. It shows A is enough, not that nothing else adds.
- The exchanged window holds the ground next to the target too; one frame shown 10 times is not a played duel.
- 12 % of the births have a recorded angle over 5° from the asked one; left out of the exchange, the lesson and the ground profile.
  Of 72 others seen by eye, the target is in sight in 69.
- One site. Whether the game's 500–1000 m arenas have such a cue is not measured.

`ev=6178cac7 on=observation,network,loss,reward` — disposable scripts, not in the repo.

## Candidates

| viewpoint | mechanism | stopped at | picked | run | game |
|---|---|---|---|---|---|
| session | turn learned ahead comes out wrong behind | standing for A, carried by the scenery of the single site; B: flaw, nothing paid behind when the mirror formed |  |  |  |
